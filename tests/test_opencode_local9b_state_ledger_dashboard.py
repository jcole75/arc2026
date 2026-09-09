from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "encoding_dashboard_local9b_state_ledger",
    Path(__file__).parents[1] / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


RUN_ID = "opencode_local9b_state_ledger_smoke_20260908"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _fixture(tmp_path: Path, *, receipt: bool = False, include_flag: bool = True):
    control = tmp_path / "control"
    archive = tmp_path / "archive"
    task_ids = ["332efdb3", "d4c90558"]
    _write(archive / "challenges.json", {
        task_id: {"train": [], "test": [{"input": [[index]]}]}
        for index, task_id in enumerate(task_ids)
    })
    plan = {
        "run_id": RUN_ID,
        "source": "ARC-AGI-2 public training",
        "task_ids": task_ids,
        "challenge_sha256": hashlib.sha256(
            (archive / "challenges.json").read_bytes()
        ).hexdigest(),
        "commands": ["--autonomous-artifact-contract"] + (
            ["--rlm-state-ledger"] if include_flag else []
        ),
        "treatment": "baseline autonomous artifact contract plus REPL state inventory",
    }
    _write(archive / "PLAN.json", plan)
    plan_sha = hashlib.sha256((archive / "PLAN.json").read_bytes()).hexdigest()
    if receipt:
        _write(control / "FIXED_DISPATCH_RECEIPT.json", {
            "status": "dispatched",
            "archive": str(archive),
            "plan_sha256": plan_sha,
            "training_only": True,
            "public_score_claim": False,
        })
    return control, archive


def _patch_paths(monkeypatch, control: Path, archive: Path) -> None:
    monkeypatch.setattr(MODULE, "LOCAL9B_STATE_LEDGER_CONTROL", control)
    monkeypatch.setattr(MODULE, "LOCAL9B_STATE_LEDGER_ARCHIVE", archive)


def test_state_ledger_card_is_prepared_and_inert_without_fixed_receipt(
    monkeypatch, tmp_path
):
    control, archive = _fixture(tmp_path, receipt=False)
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.local9b_state_ledger_snapshot()

    assert snapshot["run"] == "local9b_state_ledger_smoke"
    assert snapshot["run_id"] == RUN_ID
    assert snapshot["visible"] is False
    assert snapshot["fixed_receipt_valid"] is False
    assert snapshot["state_ledger"] == {
        "enabled": True,
        "declared_in_plan": True,
        "flag": "--rlm-state-ledger",
        "baseline_run_id": "opencode_local9b_autonomous_smoke_20260908_fixed",
        "comparison_scope": "same two public-training tasks and autonomous config",
    }
    assert snapshot["score_available"] is False
    assert "reasoning-efficiency" in snapshot["classification"]


def test_state_ledger_receipt_uses_strict_training_projection_without_public_score(
    monkeypatch, tmp_path
):
    control, archive = _fixture(tmp_path, receipt=True)
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.local9b_state_ledger_snapshot()

    assert snapshot["visible"] is True
    assert snapshot["activated"] is True
    assert snapshot["fixed_receipt_valid"] is True
    assert snapshot["scope"] == "PUBLIC TRAINING"
    assert snapshot["status"] == "unknown"
    assert snapshot["completed_tasks"] == 0
    assert snapshot["official_top1_points"] is None
    assert snapshot["official_top2_points"] is None
    assert snapshot["source"]["state_ledger"] is True
    assert "no public-evaluation accuracy" in snapshot["provenance"]


def test_state_ledger_card_rejects_receipt_when_plan_does_not_declare_flag(
    monkeypatch, tmp_path
):
    control, archive = _fixture(tmp_path, receipt=True, include_flag=False)
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.local9b_state_ledger_snapshot()

    assert snapshot["state_ledger"]["enabled"] is False
    assert snapshot["fixed_receipt_valid"] is False
    assert snapshot["visible"] is False
    assert "does not declare" in snapshot["activation_reason"]


def test_state_ledger_card_and_route_are_hidden_until_activated():
    root = Path(__file__).parents[1]
    html = (root / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    server = (root / "scripts/serve_opencode_encoding_dashboard.py").read_text(
        encoding="utf-8"
    )
    assert '<section id="local9b-state-ledger-smoke-section" hidden>' in html
    assert '<a hidden id="local9b-state-ledger-smoke-nav"' in html
    assert "/api/local9b-state-ledger-smoke" in html
    assert "/api/local9b-state-ledger-smoke" in server
    assert "--rlm-state-ledger" in html
    assert "reasoning-efficiency integration diagnostic" in server
