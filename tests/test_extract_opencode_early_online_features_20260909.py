from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.extract_opencode_early_online_features_20260909 import (  # noqa: E402
    FeatureInputError,
    extract_online_features,
    write_snapshot,
)
from scripts import opencode_early_answer_worker as worker  # noqa: E402


PANEL = "a" * 64


def _dump(path: Path, value: dict) -> bytes:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(data)
    return data


def _candidate_id(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _receipt(
    root: Path,
    task_id: str,
    label: str,
    *,
    published: float,
    marker_published: float | None = None,
    source: float | None = None,
    metrics: dict | None = None,
    panel: str = PANEL,
    marker_receipt_hash: str | None = None,
) -> None:
    task_dir = root / "candidates" / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    candidate_id = _candidate_id(label)
    candidate_path = task_dir / f"{candidate_id}.candidate.json"
    receipt_path = task_dir / f"{candidate_id}.receipt.json"
    marker_path = task_dir / f"{candidate_id}.COMPLETE.json"
    # This deliberately is not JSON.  The extractor must prove the immutable
    # candidate file exists, but must never open a candidate payload/query grid.
    candidate_path.write_bytes(b"candidate payload is intentionally unreadable by this test")
    receipt = {
        "schema_version": worker.CANDIDATE_SCHEMA_VERSION,
        "candidate_kind": "preterminal_host_prediction",
        "status": "published",
        "candidate_id": candidate_id,
        "run_id": "online-test-run",
        "task_id": task_id,
        "snapshot_ordinal": 0,
        "source_sha256": "b" * 64,
        "source_escrow_path": str(root / "escrow" / f"{label}.py"),
        "training_metrics": metrics,
        "challenge_manifest_sha256": panel,
        "query_results": "must never be inspected by online extractor",
        "submission_candidate_path": str(candidate_path),
        "candidate_sha256": "c" * 64,
        "execution_started_unix": published - 10,
        "execution_finished_unix": published - 5,
        "publication_started_unix": published - 2,
        "candidate_published_unix": published,
        "candidate_published": True,
        "source_observed_before_task_terminal": True,
        "query_labels_or_solutions_loaded": False,
        "scoring_performed": False,
        "model_feedback_sent": False,
        "receipt_path": str(receipt_path),
    }
    if source is not None:
        receipt["source_observed_unix"] = source
    receipt_bytes = _dump(receipt_path, receipt)
    marker = {
        "schema_version": "opencode-early-answer-complete-v1",
        "status": "complete",
        "candidate_id": candidate_id,
        "candidate_sha256": "c" * 64,
        "receipt_sha256": marker_receipt_hash or worker.sha256_bytes(receipt_bytes),
        "published_unix": marker_published if marker_published is not None else published + 1,
        "candidate_path": str(candidate_path),
        "receipt_path": str(receipt_path),
    }
    _dump(marker_path, marker)


def test_features_are_as_of_bound_and_never_open_candidate_payload(tmp_path: Path):
    task = "task-a"
    _receipt(
        tmp_path,
        task,
        "one",
        published=120,
        source=111,
        metrics={"exact_pairs": 1, "pair_count": 2, "cell_correct": 4, "cell_count": 4},
    )
    _receipt(
        tmp_path,
        task,
        "two",
        published=160,
        source=151,
        metrics={"exact_pairs": 2, "pair_count": 2, "cell_correct": 3, "cell_count": 4},
    )
    _receipt(
        tmp_path,
        task,
        "three",
        published=190,
        source=181,
        metrics={"exact_pairs": 1, "pair_count": 2, "cell_correct": 2, "cell_count": 4},
    )
    # Both receipts are discovered by the directory scan but are excluded by
    # the immutable publication timestamps, so neither can leak future data.
    _receipt(
        tmp_path,
        task,
        "future-receipt",
        published=251,
        source=241,
        metrics={"exact_pairs": 99, "pair_count": 99, "cell_correct": 99, "cell_count": 99},
    )
    _receipt(
        tmp_path,
        task,
        "future-marker",
        published=240,
        marker_published=251,
        source=231,
        metrics={"exact_pairs": 99, "pair_count": 99, "cell_correct": 99, "cell_count": 99},
    )

    snapshot = extract_online_features(
        tmp_path,
        run_start_unix=100,
        as_of_unix=250,
        challenge_manifest_sha256=PANEL,
        task_ids=[task],
    )
    assert snapshot["status"] == "partial"
    row = snapshot["tasks"][task]
    assert row["status"] == "observed"
    assert row["candidate_count"] == 3
    assert row["first_source_elapsed_seconds"] == 11
    assert row["first_published_candidate_elapsed_seconds"] == 20
    assert row["best_training_exact_pairs"] == 2
    assert row["best_training_exact_pair_rate"] == 1.0
    assert row["best_training_cell_rate"] == 1.0
    assert row["latest_training_fit"]["cell_correct"] == 2
    assert row["time_since_last_training_improvement_seconds"] == 90
    assert row["later_regression_count"] == 1
    assert snapshot["summary"]["eligible_receipts"] == 3
    assert snapshot["summary"]["ignored_receipts"] == 2
    assert snapshot["source_policy"]["candidate_payloads_read"] is False
    assert snapshot["source_policy"]["query_grids_read"] is False


def test_invalid_panel_and_complete_binding_remain_unknown(tmp_path: Path):
    _receipt(
        tmp_path,
        "task-a",
        "wrong-panel",
        published=120,
        metrics={"exact_pairs": 2, "pair_count": 2, "cell_correct": 4, "cell_count": 4},
        panel="d" * 64,
    )
    _receipt(
        tmp_path,
        "task-a",
        "bad-marker",
        published=130,
        metrics={"exact_pairs": 2, "pair_count": 2, "cell_correct": 4, "cell_count": 4},
        marker_receipt_hash="e" * 64,
    )
    snapshot = extract_online_features(
        tmp_path,
        run_start_unix=100,
        as_of_unix=200,
        challenge_manifest_sha256=PANEL,
        task_ids=["task-a", "task-not-present"],
    )
    assert snapshot["status"] == "partial"
    assert snapshot["tasks"]["task-a"]["status"] == "unknown"
    assert snapshot["tasks"]["task-a"]["candidate_count"] == 0
    assert snapshot["tasks"]["task-a"]["best_training"] is None
    assert snapshot["tasks"]["task-not-present"]["status"] == "unknown"
    reasons = " ".join(row["reason"] for row in snapshot["ignored_receipts"])
    assert "challenge panel binding mismatch" in reasons
    assert "does not bind receipt bytes" in reasons


def test_missing_training_metrics_are_unknown_not_failure(tmp_path: Path):
    _receipt(tmp_path, "task-a", "no-metrics", published=120, metrics=None)
    snapshot = extract_online_features(
        tmp_path,
        run_start_unix=100,
        as_of_unix=200,
        challenge_manifest_sha256=PANEL,
        task_ids=["task-a"],
    )
    row = snapshot["tasks"]["task-a"]
    assert row["status"] == "observed"
    assert row["candidate_count"] == 1
    assert row["training_metrics_status"] == "unknown"
    assert row["latest_training_fit"] is None
    assert row["later_regression_count"] is None
    assert row["best_training_exact_pair_rate"] is None


def test_candidate_symlink_is_rejected_without_opening_payload(tmp_path: Path):
    _receipt(
        tmp_path,
        "task-a",
        "symlink-candidate",
        published=120,
        metrics={"exact_pairs": 2, "pair_count": 2, "cell_correct": 4, "cell_count": 4},
    )
    candidate_path = next((tmp_path / "candidates" / "task-a").glob("*.candidate.json"))
    target = tmp_path / "outside-candidate.json"
    target.write_text("payload", encoding="utf-8")
    candidate_path.unlink()
    candidate_path.symlink_to(target)
    snapshot = extract_online_features(
        tmp_path,
        run_start_unix=100,
        as_of_unix=200,
        challenge_manifest_sha256=PANEL,
        task_ids=["task-a"],
    )
    assert snapshot["tasks"]["task-a"]["status"] == "unknown"
    assert "candidate payload is not a safe worker-root file" in snapshot[
        "ignored_receipts"
    ][0]["reason"]


def test_output_is_atomic_and_missing_worker_root_is_unavailable(tmp_path: Path):
    missing = tmp_path / "not-started"
    snapshot = extract_online_features(
        missing,
        run_start_unix=100,
        as_of_unix=100,
        challenge_manifest_sha256=PANEL,
        task_ids=["task-a"],
    )
    assert snapshot["status"] == "unavailable"
    assert snapshot["tasks"]["task-a"]["status"] == "unknown"
    output = tmp_path / "8T" / "features.json"
    write_snapshot(output, snapshot)
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "unavailable"
    assert not list(output.parent.glob(".*.tmp"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"run_start_unix": 200, "as_of_unix": 100},
        {"run_start_unix": 0, "as_of_unix": 1, "challenge_manifest_sha256": "not-a-hash"},
        {"run_start_unix": 0, "as_of_unix": 1, "task_ids": []},
    ],
)
def test_invalid_fixed_contract_is_rejected(tmp_path: Path, kwargs: dict):
    args = {
        "run_start_unix": 100,
        "as_of_unix": 200,
        "challenge_manifest_sha256": PANEL,
        "task_ids": ["task-a"],
    }
    args.update(kwargs)
    with pytest.raises(FeatureInputError):
        extract_online_features(tmp_path, **args)
