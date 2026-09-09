from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "encoding_dashboard_27b_autonomous_public",
    Path(__file__).parents[1] / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


RUN_ID = "opencode_rlm_27b_autonomous_random15_20260908"
COMPACTION = "qwen27_nonthinking_matched"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _fixture(
    tmp_path: Path,
    *,
    receipt: bool = False,
    contract: bool = True,
    compaction: str = COMPACTION,
) -> tuple[Path, Path, dict]:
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
        "autonomous_artifact_contract": contract,
        "single_factor_treatment": "autonomous_artifact_contract",
        "compaction_policy": compaction,
        "arms": [{"name": "text", "vision": False, "compaction_policy": compaction}],
        "model": "Qwen3.8-27B NVFP4",
        "model_id": "qwen38-nvfp4",
        "panel": "random15",
        "task_ids": task_ids,
        "task_count": 2,
        "query_count": 2,
        "concurrency": 15,
        "challenge_sha256": challenge_sha,
        "known_training_collection_overlap_ids": ["a1b2c3d4"],
        "learning_exposure": ["a1b2c3d4"],
        "remote_output": "/lambda/nfs/east-3/arc2026-drm/runs/" + RUN_ID,
        "exposure_limitation": "one prior training overlap is disclosed",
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
    monkeypatch.setattr(MODULE, "RLM_27B_AUTONOMOUS_PUBLIC_EVAL_CONTROL", control)
    monkeypatch.setattr(MODULE, "RLM_27B_AUTONOMOUS_PUBLIC_EVAL_ARCHIVE", archive)


def test_27b_autonomous_plan_is_prepared_without_dispatch(monkeypatch, tmp_path):
    control, archive, _ = _fixture(tmp_path)
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.rlm_27b_autonomous_public_eval_snapshot()

    assert snapshot["run"] == "rlm27bautonomouspublic"
    assert snapshot["run_id"] == RUN_ID
    assert snapshot["status"] == "prepared"
    assert snapshot["prepared"] is True
    assert snapshot["plan_valid"] is True
    assert snapshot["dispatch_receipt_present"] is False
    assert snapshot["dispatch_receipt_valid"] is False
    assert snapshot["scope"] == "PUBLIC EVALUATION"
    assert snapshot["model"] == "Qwen3.8-27B NVFP4"
    assert snapshot["autonomous_artifact_contract"] is True
    assert snapshot["compaction_policy"] == COMPACTION
    assert snapshot["treatment"]["compaction_fixed"] is True
    assert snapshot["official_top2_points"] is None
    assert snapshot["remote_evidence"]["present"] is False
    assert snapshot["source"]["inherited_panel"] == (
        "random15 / 15 tasks / 23 prompt-only queries"
    )


def test_27b_dispatch_without_remote_evidence_stays_queued_and_scoreless(
    monkeypatch, tmp_path
):
    control, archive, _ = _fixture(tmp_path, receipt=True)
    _patch_paths(monkeypatch, control, archive)
    _write(control / "LIVE_STATUS.json", {"status": "running"})
    _write(control / "live_score/LIVE_SCORE.json", {
        "status": "running",
        "panel_ids": ["a1b2c3d4", "e5f6a7b8"],
        "arms": {"text": {"complete_tasks": 1, "official_top2_points": 1.0}},
    })

    snapshot = MODULE.rlm_27b_autonomous_public_eval_snapshot()

    assert snapshot["dispatch_receipt_valid"] is True
    assert snapshot["status"] == "queued"
    assert snapshot["state"] == {"name": "queued", "active": True, "final": False}
    assert snapshot["remote_evidence"]["present"] is False
    assert snapshot["completed_tasks"] == 0
    assert snapshot["official_top2_points"] is None
    assert snapshot["rows"] == []
    assert "waiting for synchronized remote runtime evidence" in snapshot["warning"]


def test_27b_remote_marker_promotes_receipt_to_running(monkeypatch, tmp_path):
    control, archive, _ = _fixture(tmp_path, receipt=True)
    _patch_paths(monkeypatch, control, archive)
    _write(control / "LIVE_STATUS.json", {"status": "running"})
    _write(archive / "LIVE_STATUS.json", {"status": "running", "observed_unix": 10})

    snapshot = MODULE.rlm_27b_autonomous_public_eval_snapshot()

    assert snapshot["dispatch_receipt_valid"] is True
    assert snapshot["remote_evidence"]["present"] is True
    assert snapshot["status"] == "running"
    assert snapshot["state"]["active"] is True
    assert snapshot["source"]["remote_evidence"]["paths"]


def test_27b_server_startup_does_not_claim_tasks_are_generating(monkeypatch, tmp_path):
    control, archive, _ = _fixture(tmp_path, receipt=True)
    _patch_paths(monkeypatch, control, archive)
    _write(control / "LIVE_STATUS.json", {"status": "running"})
    _write(archive / "LIVE_STATUS.json", {"status": "running", "observed_unix": 10})
    _write(archive / "text/STARTUP_STATUS.json", {"status": "waiting_for_health"})
    snapshot = MODULE.rlm_27b_autonomous_public_eval_snapshot()
    assert snapshot["status"] == "starting"
    assert all(row["status"] == "waiting_for_server" for row in snapshot["rows"])
    _write(archive / "text/STARTUP_STATUS.json", {"status": "ready"})
    assert MODULE.rlm_27b_autonomous_public_eval_snapshot()["status"] == "running"


def test_27b_rejects_wrong_autonomous_treatment(monkeypatch, tmp_path):
    control, archive, _ = _fixture(
        tmp_path, contract=False, compaction="qwen27_thinking_default"
    )
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.rlm_27b_autonomous_public_eval_snapshot()

    assert snapshot["plan_valid"] is False
    assert snapshot["prepared"] is True
    assert snapshot["dispatch_receipt_valid"] is False
    assert snapshot["status"] == "prepared"
    assert snapshot["official_top1_points"] is None
    assert snapshot["official_top2_points"] is None
    assert snapshot["rows"] == []


def test_27b_research_task_route_and_card_are_label_safe():
    root = Path(__file__).parents[1]
    html = (root / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    server = (root / "scripts/serve_opencode_encoding_dashboard.py").read_text(
        encoding="utf-8"
    )
    assert '<section id="rlm-27b-autonomous-public-eval-current-section" hidden>' in html
    assert '<a hidden id="rlm-27b-autonomous-public-nav"' in html
    assert "/api/gh200-rlm-27b-autonomous-public-eval15" in html
    assert "/api/gh200-rlm-27b-autonomous-public-eval15" in server
    assert "loadResearchTask('rlm27bautonomouspublic'" in html
    assert "'rlm27bautonomouspublic'" in server
    assert "Qwen3.8-27B NVFP4" in html
    assert "PUBLIC EVALUATION" in html
    assert "qwen27_nonthinking_matched" in html
