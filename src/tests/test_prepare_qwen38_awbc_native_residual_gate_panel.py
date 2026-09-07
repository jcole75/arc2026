from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.prepare_qwen38_awbc_native_residual_gate_panel_20260902 import (  # noqa: E402
    FailClosed,
    audit_panel,
    main,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _make_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    challenges = {
        task_id: {
            "train": [{"input": [[1]], "output": [[1]]}],
            "test": [{"input": [[2]]}],
        }
        for task_id in ("a", "b", "c", "d")
    }
    challenges_path = tmp_path / "challenges.json"
    _write_json(challenges_path, challenges)

    exclusions_path = tmp_path / "exclusions.json"
    _write_json(
        exclusions_path,
        {
            "schema_version": "test-exclusions-v1",
            "sources": [{"name": "prior-panel", "task_ids": ["b"]}],
            "excluded_task_ids": ["b"],
            "selection_labels_used": False,
            "selection_shapes_used": False,
            "selection_runtimes_used": False,
        },
    )

    nvarc_root = tmp_path / "nvarc"
    nvarc_root.mkdir()
    submission = {task_id: [{"attempt_1": [[1]], "attempt_2": [[2]]}] for task_id in challenges}
    _write_json(nvarc_root / "submission.json", submission)
    # This is the existing classify_nvarc_slots shape, without any labels.
    _write_json(
        nvarc_root / "slot_report.json",
        {
            "summary": {"query_count": 4},
            "slots": {
                "a": [{"kept": [], "empty": ["attempt_1", "attempt_2"]}],
                "b": [{"kept": ["attempt_1", "attempt_2"], "empty": []}],
                "c": [{"kept": ["attempt_1"], "empty": ["attempt_2"]}],
                "d": [{"kept": [], "empty": ["attempt_1"]}],
            },
        },
    )
    marker = nvarc_root / "NVARC_PREDICTIONS_COMPLETE"
    marker.write_text("frozen\n", encoding="utf-8")
    receipt = {
        "schema_version": "test-nvarc-freeze-v1",
        "status": "frozen",
        "submission_path": "submission.json",
        "slot_report_path": "slot_report.json",
        "submission_sha256": _sha256(nvarc_root / "submission.json"),
        "slot_report_sha256": _sha256(nvarc_root / "slot_report.json"),
        "completion_marker": marker.name,
        "completion_marker_sha256": _sha256(marker),
        "task_ids": sorted(challenges),
        "task_ids_sha256": hashlib.sha256(b"a\nb\nc\nd\n").hexdigest(),
        "labels_used_for_generation": False,
        "test_inputs_executed": False,
        "execution_feedback_to_model": False,
        "solutions_available_to_generation": False,
    }
    _write_json(nvarc_root / "NVARC_FREEZE.json", receipt)
    sums = nvarc_root / "SHA256SUMS"
    entries = [
        ("submission.json", _sha256(nvarc_root / "submission.json")),
        ("slot_report.json", _sha256(nvarc_root / "slot_report.json")),
        ("NVARC_FREEZE.json", _sha256(nvarc_root / "NVARC_FREEZE.json")),
        (marker.name, _sha256(marker)),
    ]
    sums.write_text("".join(f"{digest}  {name}\n" for name, digest in entries), encoding="utf-8")
    return challenges_path, exclusions_path, nvarc_root


def test_panel_selection_requires_sealed_nvarc(tmp_path: Path) -> None:
    challenges_path, exclusions_path, nvarc_root = _make_inputs(tmp_path)
    nvarc_root.joinpath("NVARC_PREDICTIONS_COMPLETE").unlink()
    assert (
        main(
            [
                "--challenges",
                str(challenges_path),
                "--nvarc-root",
                str(nvarc_root),
                "--exclusions",
                str(exclusions_path),
                "--output",
                str(tmp_path / "panel.json"),
                "--panel-size",
                "2",
            ]
        )
        == 2
    )


def test_panel_selection_is_disjoint_and_label_blind(tmp_path: Path) -> None:
    challenges_path, exclusions_path, nvarc_root = _make_inputs(tmp_path)
    output = tmp_path / "panel.json"
    assert (
        main(
            [
                "--challenges",
                str(challenges_path),
                "--nvarc-root",
                str(nvarc_root),
                "--exclusions",
                str(exclusions_path),
                "--output",
                str(output),
                "--panel-size",
                "2",
            ]
        )
        == 0
    )
    panel = json.loads(output.read_text(encoding="utf-8"))
    assert panel["status"] == "frozen_before_generation"
    assert len(panel["task_ids"]) == 2
    assert set(panel["task_ids"]) <= {"a", "c", "d"}
    assert "b" not in panel["task_ids"]
    assert panel["generation_boundary"]["solution_labels_to_generation_or_adaptation"] is False
    assert panel["selection"]["solution_labels_used"] is False
    assert panel["selection"]["test_shapes_used"] is False
    assert panel["nvarc_freeze"]["submission_sha256"] == _sha256(nvarc_root / "submission.json")


def test_panel_audit_detects_changed_slot_report(tmp_path: Path) -> None:
    challenges_path, exclusions_path, nvarc_root = _make_inputs(tmp_path)
    output = tmp_path / "panel.json"
    assert (
        main(
            [
                "--challenges",
                str(challenges_path),
                "--nvarc-root",
                str(nvarc_root),
                "--exclusions",
                str(exclusions_path),
                "--output",
                str(output),
                "--panel-size",
                "2",
            ]
        )
        == 0
    )
    payload = json.loads((nvarc_root / "slot_report.json").read_text(encoding="utf-8"))
    payload["slots"]["a"][0]["empty"] = []
    _write_json(nvarc_root / "slot_report.json", payload)
    with pytest.raises(FailClosed, match=r"SHA256SUMS mismatch for slot_report\.json"):
        audit_panel(output, challenges_path, nvarc_root, exclusions_path)


def test_panel_audit_round_trip(tmp_path: Path) -> None:
    challenges_path, exclusions_path, nvarc_root = _make_inputs(tmp_path)
    output = tmp_path / "panel.json"
    assert (
        main(
            [
                "--challenges",
                str(challenges_path),
                "--nvarc-root",
                str(nvarc_root),
                "--exclusions",
                str(exclusions_path),
                "--output",
                str(output),
                "--panel-size",
                "2",
            ]
        )
        == 0
    )
    result = audit_panel(output, challenges_path, nvarc_root, exclusions_path)
    assert result["status"] == "PASS"
    assert result["panel_task_count"] == 2
