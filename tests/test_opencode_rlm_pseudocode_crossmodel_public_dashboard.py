"""Receipt-gated dashboard coverage for the public pseudocode crossmodel run."""

import hashlib
import importlib
import json
from pathlib import Path
import sys
import threading
from urllib.request import urlopen


ROOT = Path(__file__).parents[1]


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _fixture(tmp_path: Path):
    run_id = "opencode_rlm_pseudocode_crossmodel_random15_checkpointed_20260908"
    control = tmp_path / "eval_out" / run_id
    bundle = control / "bundle"
    task_ids = ["task-a", "task-b"]
    challenges = {
        "task-a": {"train": [], "test": [{"input": [[0]]}]},
        "task-b": {"train": [], "test": [{"input": [[1]]}]},
    }
    challenge_path = bundle / "challenges.json"
    _write_json(challenge_path, challenges)
    plan = {
        "run_id": run_id,
        "public_eval": True,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_solution_file_read": False,
        "task_ids": task_ids,
        "task_count": 2,
        "query_count": 2,
        "challenge_sha256": hashlib.sha256(challenge_path.read_bytes()).hexdigest(),
        "panel": "random15",
        "output": "/workspace/crossmodel-public",
        "remote_output": "/workspace/crossmodel-public",
        "panel_selection": {"panel": "random15", "known_training_collection_overlap_ids": ["task-a"]},
    }
    plan_path = bundle / "PLAN.json"
    _write_json(plan_path, plan)
    return control, plan_path, challenge_path, plan


def _dashboard_module():
    spec = importlib.util.spec_from_file_location(
        "crossmodel_public_dashboard_test_module",
        ROOT / "scripts/serve_opencode_encoding_dashboard.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _matching_receipt(plan_path: Path, plan: dict):
    return {
        "run_id": plan["run_id"],
        "controller_pid": 12345,
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "challenge_sha256": plan["challenge_sha256"],
        "remote_output": plan["remote_output"],
    }


def test_public_crossmodel_dashboard_is_prepared_until_receipt(monkeypatch, tmp_path):
    module = _dashboard_module()
    control, _plan_path, _challenge_path, _plan = _fixture(tmp_path)
    monkeypatch.setattr(module, "PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL", control)
    monkeypatch.setattr(module, "PSEUDOCODE_CROSSMODEL_PUBLIC_ARCHIVE", tmp_path / "archive")

    payload = module.pseudocode_crossmodel_public_snapshot()

    assert payload["status"] == "prepared"
    assert payload["scope"] == "PUBLIC EVALUATION"
    assert payload["dispatch_receipt_present"] is False
    assert payload["dispatch_receipt_valid"] is False
    assert payload["official_top2_points"] is None
    assert payload["source"]["query_labels_used_only_host_side"] is True
    assert payload["expected_tasks"] == 2
    assert payload["expected_queries"] == 2


def test_public_crossmodel_dashboard_projects_queued_only_after_bound_receipt(
    monkeypatch, tmp_path,
):
    module = _dashboard_module()
    control, plan_path, _challenge_path, plan = _fixture(tmp_path)
    _write_json(control / "DISPATCH_RECEIPT.json", _matching_receipt(plan_path, plan))
    monkeypatch.setattr(module, "PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL", control)
    monkeypatch.setattr(module, "PSEUDOCODE_CROSSMODEL_PUBLIC_ARCHIVE", tmp_path / "archive")

    payload = module.pseudocode_crossmodel_public_snapshot()

    assert payload["status"] == "queued"
    assert payload["state"]["active"] is True
    assert payload["dispatch_receipt_present"] is True
    assert payload["dispatch_receipt_valid"] is True
    assert payload["official_top2_points"] is None
    assert all(row["status"] == "queued" for row in payload["rows"])


def test_public_crossmodel_dashboard_rejects_wrong_receipt_hash(monkeypatch, tmp_path):
    module = _dashboard_module()
    control, plan_path, _challenge_path, plan = _fixture(tmp_path)
    receipt = _matching_receipt(plan_path, plan)
    receipt["plan_sha256"] = "wrong-plan"
    _write_json(control / "DISPATCH_RECEIPT.json", receipt)
    # A stale/live file must not leak its score while the receipt is invalid.
    _write_json(control / "LIVE_STATUS.json", {
        "run_id": plan["run_id"],
        "schema_version": "opencode-rlm-pseudocode-public-checkpoint-observer-v1",
        "status": "complete",
        "official_top2_points": 99.0,
        "source": {"challenge_sha256": plan["challenge_sha256"]},
    })
    monkeypatch.setattr(module, "PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL", control)
    monkeypatch.setattr(module, "PSEUDOCODE_CROSSMODEL_PUBLIC_ARCHIVE", tmp_path / "archive")

    payload = module.pseudocode_crossmodel_public_snapshot()

    assert payload["status"] == "prepared"
    assert payload["dispatch_receipt_present"] is True
    assert payload["dispatch_receipt_valid"] is False
    assert payload["official_top1_points"] is None
    assert payload["official_top2_points"] is None


def test_public_crossmodel_dashboard_accepts_live_snapshot_without_teacher_score(
    monkeypatch, tmp_path,
):
    module = _dashboard_module()
    control, plan_path, _challenge_path, plan = _fixture(tmp_path)
    _write_json(control / "DISPATCH_RECEIPT.json", _matching_receipt(plan_path, plan))
    _write_json(control / "LIVE_STATUS.json", {
        "run_id": plan["run_id"],
        "schema_version": "opencode-rlm-pseudocode-public-checkpoint-observer-v1",
        "status": "running",
        "current_stage": "coder27",
        "official_top1_points": 1.0,
        "official_top2_points": 2.0,
        "stages": [
            {"name": "teacher27", "status": "complete", "official_top2_points": None},
            {"name": "coder27", "status": "running", "official_equivalent_top2_points": 2.0},
            {"name": "coder9", "status": "queued", "official_equivalent_top2_points": None},
        ],
        "source": {
            "archive_root": str(tmp_path / "archive"),
            "challenge_sha256": plan["challenge_sha256"],
        },
    })
    monkeypatch.setattr(module, "PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL", control)
    monkeypatch.setattr(module, "PSEUDOCODE_CROSSMODEL_PUBLIC_ARCHIVE", tmp_path / "archive")

    payload = module.pseudocode_crossmodel_public_snapshot()

    assert payload["status"] == "running"
    assert payload["current_stage"] == "coder27"
    assert payload["official_top2_points"] == 2.0
    teacher = next(stage for stage in payload["stages"] if stage["name"] == "teacher27")
    assert teacher["official_top2_points"] is None
    assert payload["source"]["query_labels_used_only_host_side"] is True


def test_public_crossmodel_http_route_returns_receipt_gated_snapshot(monkeypatch, tmp_path):
    module = _dashboard_module()
    control, plan_path, _challenge_path, plan = _fixture(tmp_path)
    _write_json(control / "DISPATCH_RECEIPT.json", _matching_receipt(plan_path, plan))
    _write_json(control / "LIVE_STATUS.json", {"run_id": plan["run_id"], "status": "queued"})
    monkeypatch.setattr(module, "PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL", control)
    monkeypatch.setattr(module, "PSEUDOCODE_CROSSMODEL_PUBLIC_ARCHIVE", tmp_path / "archive")
    server = module.ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/gh200-rlm-pseudocode-crossmodel-public",
            timeout=5,
        ) as response:
            payload = json.loads(response.read())
        assert payload["run"] == "pseudocodecrossmodelpublic"
        assert payload["status"] == "queued"
        assert payload["dispatch_receipt_valid"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_public_crossmodel_summary_hook_requires_receipt_and_explicit_sync(
    monkeypatch, tmp_path,
):
    summary = importlib.import_module("scripts.observe_opencode_rlm_summary_pair_training15")
    observer = importlib.import_module(
        "scripts.observe_opencode_rlm_pseudocode_crossmodel_public_random15"
    )
    # The managed observer imports this module by its top-level scripts name.
    sys.modules["observe_opencode_rlm_pseudocode_crossmodel_public_random15"] = observer
    control, plan_path, challenge_path, plan = _fixture(tmp_path)
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    calls = []
    monkeypatch.setattr(observer, "sync_once", lambda **kwargs: calls.append(kwargs) or {"status": "ok"})
    _write_json(control / "DASHBOARD_SYNC.json", {
        "enabled": True,
        "remote_host": "ubuntu@example",
        "remote_port": 22,
        "ssh_key": "/tmp/id",
        "remote_run_root": plan["remote_output"],
        "archive_root": str(tmp_path / "archive"),
    })
    # A prepared plan plus opt-in metadata still cannot trigger sync.
    summary.sync_opted_in_pseudocode_crossmodel_public()
    assert calls == []

    _write_json(control / "DISPATCH_RECEIPT.json", _matching_receipt(plan_path, plan))
    summary.sync_opted_in_pseudocode_crossmodel_public()
    assert len(calls) == 1
    assert calls[0]["run_id"] == observer.RUN_ID
    assert calls[0]["remote_run_root"] == plan["remote_output"]


def test_public_crossmodel_dashboard_html_has_explicit_card_and_route():
    html = (ROOT / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    assert 'id="rlm-pseudocode-crossmodel-public-current-section"' in html
    assert "PUBLIC EVALUATION" in html
    assert "/api/gh200-rlm-pseudocode-crossmodel-public" in html
    assert "pseudocodecrossmodelpublic" in html
    assert "teacher" in html and "coder9" in html
    assert "Valid teacher handoffs" in html
    assert "HANDOFF ERROR" in html
