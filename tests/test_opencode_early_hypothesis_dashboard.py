"""Receipt/marker-gated dashboard coverage for the early-hypothesis pair."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import threading
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "early_hypothesis_dashboard",
    ROOT / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


PAIR_ID = "opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1"
CONTROL_ID = "opencode_rlm_27b_early_hypothesis_control_random15_20260909_importfix1"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _plan(run_id: str, role: str, challenge_sha: str, predecessor: str) -> dict:
    return {
        "metadata_revision": "early-runnable-hypothesis-v1",
        "run_id": run_id,
        "matched_pair_id": PAIR_ID,
        "matched_pair_role": role,
        "public_eval_single_arm": True,
        "public_eval_comparison": False,
        "single_arm_command_reference": "matched_public_rlm_plus_compaction",
        "predecessor": predecessor,
        "predecessor_gate": None,
        "predecessor_success_marker": "COMPLETED",
        "predecessor_terminal_marker": "TERMINAL",
        "autonomous_artifact_contract": True,
        "compaction_policy": "qwen27_nonthinking_matched",
        "native_compaction_continue": False,
        "early_runnable_hypothesis": role == "treatment",
        "early_runnable_hypothesis_effective_prompt_sha256": (
            "a" * 64 if role == "treatment" else None
        ),
        "arms": [{"name": "text", "vision": False}],
        "model": "Qwen3.8-27B NVFP4",
        "model_id": "qwen38-nvfp4",
        "panel": "random15",
        "task_ids": ["a1b2c3d4", "e5f6a7b8"],
        "task_count": 2,
        "query_count": 2,
        "concurrency": 15,
        "seed": 20260910,
        "challenge_sha256": challenge_sha,
        "remote_output": "/lambda/nfs/east-3/arc2026-drm/runs/" + run_id,
    }


def _fixture(tmp_path: Path):
    controls = tmp_path / "eval_out"
    archives = tmp_path / "archives"
    preparation = tmp_path / "pair-preparation"
    tasks = {
        "a1b2c3d4": {"train": [], "test": [{"input": [[0]]}]},
        "e5f6a7b8": {"train": [], "test": [{"input": [[1]]}]},
    }
    plans = {}
    for role, run_id, predecessor in (
        ("control", CONTROL_ID, "/native"),
        ("treatment", PAIR_ID, "/control"),
    ):
        bundle = controls / run_id / "bundle"
        challenge = bundle / "challenges.json"
        _write(challenge, tasks)
        plan = _plan(run_id, role, hashlib.sha256(challenge.read_bytes()).hexdigest(), predecessor)
        _write(bundle / "PLAN.json", plan)
        plans[role] = plan
        (archives / run_id).mkdir(parents=True, exist_ok=True)
    return controls, archives, preparation, plans


def _patch(monkeypatch, controls, archives, preparation):
    monkeypatch.setattr(MODULE, "RLM_EARLY_HYPOTHESIS_CONTROL", controls / CONTROL_ID)
    monkeypatch.setattr(MODULE, "RLM_EARLY_HYPOTHESIS_TREATMENT", controls / PAIR_ID)
    monkeypatch.setattr(MODULE, "RLM_EARLY_HYPOTHESIS_CONTROL_ARCHIVE", archives / CONTROL_ID)
    monkeypatch.setattr(MODULE, "RLM_EARLY_HYPOTHESIS_TREATMENT_ARCHIVE", archives / PAIR_ID)
    monkeypatch.setattr(MODULE, "RLM_EARLY_HYPOTHESIS_PREPARATION", preparation)


def _receipt(control: Path, plan: dict):
    plan_path = control / "bundle/PLAN.json"
    _write(control / "DISPATCH_RECEIPT.json", {
        "run_id": plan["run_id"],
        "pid": 1234,
        "controller_pid": 1234,
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "status": "queued",
        "remote_output": plan["remote_output"],
    })


def test_early_hypothesis_pair_prepared_state_is_visible_without_dispatch(monkeypatch, tmp_path):
    controls, archives, preparation, _plans = _fixture(tmp_path)
    _patch(monkeypatch, controls, archives, preparation)

    snapshot = MODULE.rlm_early_hypothesis_pair_snapshot()

    assert snapshot["status"] == "prepared"
    assert snapshot["plan_valid"] is True
    assert snapshot["dispatch_receipt_valid"] is False
    assert [arm["pair_role"] for arm in snapshot["arms"]] == ["control", "treatment"]
    assert [arm["early_runnable_hypothesis"] for arm in snapshot["arms"]] == [False, True]
    assert snapshot["source"]["query_labels_used_only_host_side"] is True


def test_early_hypothesis_pair_promotes_queue_and_live_markers_per_arm(monkeypatch, tmp_path):
    controls, archives, preparation, plans = _fixture(tmp_path)
    _patch(monkeypatch, controls, archives, preparation)
    for role, run_id in (("control", CONTROL_ID), ("treatment", PAIR_ID)):
        _receipt(controls / run_id, plans[role])
        (archives / run_id / "QUEUED").write_text("1788937586\n")

    queued = MODULE.rlm_early_hypothesis_pair_snapshot()
    assert queued["status"] == "queued"
    assert all(arm["status"] == "queued" for arm in queued["arms"])
    assert all(arm["completed_tasks"] == 0 for arm in queued["arms"])
    assert all(arm["official_top1_points"] is None for arm in queued["arms"])
    assert all(arm["official_top2_points"] is None for arm in queued["arms"])
    assert all(arm["score_status"] == "unavailable" for arm in queued["arms"])
    assert all(
        row.get("top1_points") is None and row.get("top2_points") is None
        for arm in queued["arms"] for row in arm.get("rows", [])
    )

    for run_id in (CONTROL_ID, PAIR_ID):
        _write(archives / run_id / "LIVE_STATUS.json", {
            "run_id": run_id,
            "status": "running",
        })
    running = MODULE.rlm_early_hypothesis_pair_snapshot()
    assert running["status"] == "running"
    assert all(arm["status"] == "running" for arm in running["arms"])


def test_early_hypothesis_task_routes_and_api_preserve_pair_identity(monkeypatch, tmp_path):
    controls, archives, preparation, plans = _fixture(tmp_path)
    _patch(monkeypatch, controls, archives, preparation)
    detail = MODULE.research_task_detail(
        "rlmearlyhypothesistreatment", "text", "a1b2c3d4",
    )
    assert detail["schema_version"] == "opencode-rlm-early-hypothesis-task-detail-v1"
    assert detail["pair_role"] == "treatment"
    assert detail["early_runnable_hypothesis"] is True
    assert detail["run_id"] == PAIR_ID
    assert detail["archive_root"] == str(archives / PAIR_ID)

    server = MODULE.ThreadingHTTPServer(("127.0.0.1", 0), MODULE.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/gh200-rlm-early-hypothesis-pair",
            timeout=5,
        ) as response:
            payload = json.loads(response.read())
        assert payload["schema_version"] == "opencode-rlm-early-hypothesis-pair-dashboard-v1"
        assert payload["status"] == "prepared"
        assert payload["source"]["provenance_root"] == str(preparation)
        assert set(payload["early_predictions"]) == {"control", "treatment"}
        assert all("score_status" in payload["early_predictions"][role]
                   for role in ("control", "treatment"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_early_hypothesis_dashboard_html_has_prepared_live_table_and_route():
    html = (ROOT / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    assert '<section id="rlm-early-hypothesis-pair-current-section">' in html
    assert "id=\"rlm-early-hypothesis-pair-current-rows\"" in html
    assert "/api/gh200-rlm-early-hypothesis-pair" in html
    assert "rlmearlyhypothesiscontrol" in html
    assert "prepared until matching dispatch receipts are verified" in html
    assert "synchronized archive markers" in html
    assert "earlyHypothesisCandidate" in html
    assert "early-hypothesis teacher charge is zero" in html
    assert "Candidate capture" in html
    assert "planned external" in html
    assert "budget censored" in html


def test_shared_reference_never_invents_control_score(monkeypatch, tmp_path):
    controls, archives, preparation, plans = _fixture(tmp_path)
    _patch(monkeypatch, controls, archives, preparation)
    reference = tmp_path / 'reference-plan.json'
    _write(reference, {'run_id': MODULE.RLM_NATIVE_COMPACTION_CONTROL_NAME})
    monkeypatch.setattr(MODULE, '_native_compaction_plan_source',
                        lambda role: (tmp_path, reference, MODULE.RLM_NATIVE_COMPACTION_CONTROL_NAME))
    for role, run_id in [('control', CONTROL_ID), ('treatment', PAIR_ID)]:
        _receipt(controls / run_id, plans[role])
        (archives / run_id / 'QUEUED').write_text('1')
    receipt = {
        'status': 'SKIPPED_REFERENCE', 'started_before_skip': False,
        'skipped_run_id': CONTROL_ID, 'treatment_run_id': PAIR_ID,
        'reference_run_id': MODULE.RLM_NATIVE_COMPACTION_CONTROL_NAME,
        'reference_plan_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
        'skipped_plan_sha256': hashlib.sha256((controls / CONTROL_ID / 'bundle/PLAN.json').read_bytes()).hexdigest(),
    }
    receipt_path = archives / CONTROL_ID / 'SKIPPED_REFERENCE.json'
    _write(receipt_path, receipt)
    snapshot = MODULE.rlm_early_hypothesis_pair_snapshot()
    assert snapshot['shared_reference_valid'] is True
    assert snapshot['status'] == 'queued'
    assert snapshot['completed_tasks'] == 0
    skipped = snapshot['arms'][0]
    assert skipped['status'] == 'skipped_reference'
    assert skipped['official_top2_points'] is None
    assert skipped['rows'] == []
    assert snapshot['shared_reference']['independent_replication'] is False
    # Even a correctly hashed receipt cannot conceal a run which started.
    (archives / CONTROL_ID / 'STARTED').write_text('2')
    assert MODULE.rlm_early_hypothesis_pair_snapshot()['shared_reference_valid'] is False
    (archives / CONTROL_ID / 'STARTED').unlink()
    receipt['reference_plan_sha256'] = '0' * 64
    _write(receipt_path, receipt)
    assert MODULE.rlm_early_hypothesis_pair_snapshot()['shared_reference_valid'] is False
