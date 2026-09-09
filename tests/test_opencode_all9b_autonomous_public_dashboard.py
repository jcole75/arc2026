from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "encoding_dashboard_all9b_autonomous_public",
    Path(__file__).parents[1] / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


RUN_ID = "opencode_rlm_all9b_autonomous_random15_20260908"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _fixture(tmp_path: Path, *, receipt: bool = False) -> tuple[Path, Path, dict]:
    control = tmp_path / "control"
    archive = tmp_path / "archive"
    task_ids = ["a1b2c3d4", "e5f6a7b8"]
    challenges = {
        task_id: {"train": [], "test": [{"input": [[index]]}]}
        for index, task_id in enumerate(task_ids)
    }
    _write(control / "bundle/challenges.json", challenges)
    challenge_sha = hashlib.sha256(
        (control / "bundle/challenges.json").read_bytes()
    ).hexdigest()
    plan = {
        "run_id": RUN_ID,
        "public_eval_single_arm": True,
        "public_eval_comparison": False,
        "autonomous_artifact_contract": True,
        "single_factor_treatment": "autonomous_artifact_contract",
        "arms": [{"name": "text", "vision": False}],
        "model": "Qwen3.5-9B BF16",
        "panel": "random15",
        "task_ids": task_ids,
        "task_count": 2,
        "query_count": 2,
        "concurrency": 15,
        "challenge_sha256": challenge_sha,
        "known_training_collection_overlap_ids": ["a1b2c3d4"],
        "remote_output": "/lambda/nfs/east-3/arc2026-drm/runs/" + RUN_ID,
        "exposure_limitation": "one known training overlap is disclosed",
    }
    plan_path = control / "bundle/PLAN.json"
    _write(plan_path, plan)
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    if receipt:
        _write(control / "DISPATCH_RECEIPT.json", {
            "run_id": RUN_ID,
            "pid": 1234,
            "controller_pid": 1234,
            "plan_sha256": plan_sha,
            "challenge_sha256": challenge_sha,
            "status": "queued",
            "remote_output": plan["remote_output"],
        })
    return control, archive, plan


def _patch_paths(monkeypatch, control: Path, archive: Path) -> None:
    monkeypatch.setattr(MODULE, "RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_CONTROL", control)
    monkeypatch.setattr(MODULE, "RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_ARCHIVE", archive)


def test_autonomous_public_plan_is_visible_as_prepared_without_dispatch(
    monkeypatch, tmp_path
):
    control, archive, _plan = _fixture(tmp_path, receipt=False)
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.rlm_all9b_autonomous_public_eval_snapshot()

    assert snapshot["status"] == "prepared"
    assert snapshot["prepared"] is True
    assert snapshot["plan_valid"] is True
    assert snapshot["dispatch_receipt_present"] is False
    assert snapshot["dispatch_receipt_valid"] is False
    assert snapshot["autonomous_artifact_contract"] is True
    assert snapshot["scope"] == "PUBLIC EVALUATION"
    assert snapshot["expected_tasks"] == 2
    assert snapshot["expected_queries"] == 2
    assert snapshot["official_top2_points"] is None
    assert snapshot["source"]["inherited_panel"] == (
        "random15 / 15 tasks / 23 prompt-only queries"
    )
    assert snapshot["source"]["known_training_collection_overlap_ids"] == [
        "a1b2c3d4"
    ]
    assert snapshot["remote_evidence"]["present"] is False


def test_autonomous_public_dispatch_without_remote_evidence_stays_queued_and_scoreless(
    monkeypatch, tmp_path
):
    control, archive, _plan = _fixture(tmp_path, receipt=True)
    _patch_paths(monkeypatch, control, archive)
    _write(control / "LIVE_STATUS.json", {"status": "running"})
    _write(control / "live_score/LIVE_SCORE.json", {
        "status": "running",
        "panel_ids": ["a1b2c3d4", "e5f6a7b8"],
        "arms": {"text": {"complete_tasks": 1, "official_top2_points": 1.0}},
    })

    snapshot = MODULE.rlm_all9b_autonomous_public_eval_snapshot()

    assert snapshot["dispatch_receipt_valid"] is True
    assert snapshot["status"] == "queued"
    assert snapshot["state"] == {"name": "queued", "active": True, "final": False}
    assert snapshot["remote_evidence"]["present"] is False
    assert snapshot["completed_tasks"] == 0
    assert snapshot["official_top2_points"] is None
    assert snapshot["rows"] == []
    assert "waiting for synchronized remote runtime evidence" in snapshot["warning"]


def test_autonomous_public_remote_marker_promotes_receipt_to_running(
    monkeypatch, tmp_path
):
    control, archive, _plan = _fixture(tmp_path, receipt=True)
    _patch_paths(monkeypatch, control, archive)
    _write(control / "LIVE_STATUS.json", {"status": "running"})
    _write(archive / "LIVE_STATUS.json", {"status": "running", "observed_unix": 10})

    snapshot = MODULE.rlm_all9b_autonomous_public_eval_snapshot()

    assert snapshot["dispatch_receipt_valid"] is True
    assert snapshot["remote_evidence"]["present"] is True
    assert snapshot["status"] == "running"
    assert snapshot["state"]["active"] is True
    assert snapshot["source"]["remote_evidence"]["paths"]


def test_autonomous_public_card_and_route_are_receipt_gated():
    root = Path(__file__).parents[1]
    html = (root / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    server = (root / "scripts/serve_opencode_encoding_dashboard.py").read_text(
        encoding="utf-8"
    )
    assert '<section id="rlm-all9b-autonomous-public-eval-current-section" hidden>' in html
    assert '<a hidden id="rlm-all9b-autonomous-public-nav"' in html
    assert "/api/gh200-rlm-all9b-autonomous-public-eval15" in html
    assert "/api/gh200-rlm-all9b-autonomous-public-eval15" in server
    assert "loadResearchTask('rlmall9bautonomouspublic'" in html
    assert "PUBLIC EVALUATION" in html
    assert "autonomous artifact contract" in html


def test_confirmation_pair_deferred_marker_is_not_reported_as_queued(monkeypatch, tmp_path):
    root = tmp_path / "matched"
    specs = {}
    for panel, run_id in (
        ("random15", "opencode_rlm_matched_random15_20260908"),
        ("confirmation15", "opencode_rlm_matched_confirmation15_20260908"),
    ):
        control = root / panel
        task_ids = ["a1b2c3d4"]
        _write(control / "PLAN.json", {
            "run_id": run_id,
            "panel": panel,
            "task_ids": task_ids,
            "task_count": 1,
            "query_count": 1,
            "arms": [
                {"name": "original", "policy": "original"},
                {"name": "rlm", "policy": "rlm"},
            ],
        })
        _write(control / "challenges.json", {
            "a1b2c3d4": {"train": [], "test": [{"input": [[0]]}]},
        })
        if panel == "confirmation15":
            _write(control / "DEFERRED.json", {
                "run_id": run_id,
                "status": "deferred_before_inference",
                "reason": "superseded by autonomous public queue",
            })
        specs[panel] = {
            "label": panel,
            "panel": panel,
            "run_id": run_id,
            "archive": tmp_path / "archive" / run_id,
        }
    monkeypatch.setattr(MODULE, "MATCHED_PUBLIC_PAIR_CONTROL", root)
    monkeypatch.setattr(MODULE, "MATCHED_PUBLIC_PAIR_SPECS", specs)

    snapshot = MODULE.gh200_rlm_matched_public_pairs_snapshot()
    confirmation = next(pair for pair in snapshot["pairs"] if pair["panel"] == "confirmation15")

    assert snapshot["status"] == "deferred"
    assert confirmation["status"] == "deferred"
    assert confirmation["deferred_before_inference"] is True
    assert confirmation["state"] == {"name": "deferred", "active": False, "final": True}
    assert confirmation["official_top2_points"] is None
    assert "superseded" in confirmation["deferred_reason"]
