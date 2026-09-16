from __future__ import annotations

import importlib.util
import hashlib
import json
import time
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "dashboard_local_research_status_kaggle_test_module",
    Path(__file__).parents[1] / "scripts/dashboard_local_research_status.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


ACTUAL_ID = "jcole75/opencode-rlm-l4x4-budgeted-diagnostic"
REQUESTED_ID = ACTUAL_ID + "-20260909"


def _dispatch(observed_unix: float) -> dict:
    return {
        "observed_unix": observed_unix,
        "requested_id": REQUESTED_ID,
        "actual_id": ACTUAL_ID,
        "url": "https://www.kaggle.com/code/" + ACTUAL_ID,
        "version": 1,
        "provider_status": "RUNNING",
        "source_cells_match_export": True,
        "machine_shape": "NvidiaL4",
        "notebook_accelerator": "nvidiaL4",
        "is_private": True,
        "internet": False,
        "requested_kernel_timeout_seconds": 7200,
    }


def _write_receipts(tmp_path: Path, dispatch: dict, provider: dict | None = None) -> Path:
    root = tmp_path / "opencode_kaggle_l4_diagnostic_20260909_preflight"
    root.mkdir()
    (root / "ROOT_KAGGLE_DISPATCH.json").write_text(json.dumps(dispatch) + "\n", encoding="utf-8")
    if provider is not None:
        (root / "PROVIDER_STATUS.json").write_text(json.dumps(provider) + "\n", encoding="utf-8")
    return root / "ROOT_KAGGLE_DISPATCH.json"


def _job(monkeypatch, dispatch_path: Path) -> dict:
    monkeypatch.setattr(MODULE, "KAGGLE_L4_DIAGNOSTIC_DISPATCH", dispatch_path)
    result = MODULE._kaggle_l4_diagnostic_job()
    assert result is not None
    return result


def test_fresh_matching_provider_status_projects_real_kaggle_run(monkeypatch, tmp_path):
    now = time.time()
    dispatch = _dispatch(now - 5)
    provider = {
        "observed_unix": now,
        "kernel_id": ACTUAL_ID,
        "version": 1,
        "provider_status": "RUNNING",
        "evidence": "Kaggle kernels status returned KernelWorkerStatus.RUNNING",
        "model_readiness": "not_yet_observed",
        "outputs_available": False,
    }
    dispatch_path = _write_receipts(tmp_path, dispatch, provider)

    job = _job(monkeypatch, dispatch_path)

    assert job["status"] == "running"
    assert job["provider_status"] == "RUNNING"
    assert job["provider_status_receipt_matches_dispatch"] is True
    assert job["kernel_id"] == ACTUAL_ID
    assert job["requested_kernel_id"] == REQUESTED_ID
    assert job["canonical_url"] == "https://www.kaggle.com/code/" + ACTUAL_ID
    assert job["phase"] == "Kaggle provider RUNNING · model readiness not observed"
    assert "3 training tasks then 15 exposed eval tasks" in job["detail"]
    assert "c3→15" in job["detail"]
    assert "2h ceiling" in job["detail"]
    assert job["expected_tasks"] == 15
    assert job["outputs_available"] is False
    assert job["model_readiness"] == "not_yet_observed"
    assert job["official_score_available"] is False
    assert job["score_available"] is False
    assert job["arc_score"] is None


def test_runtime_ceiling_uses_exact_dispatched_budget(monkeypatch, tmp_path):
    dispatch = _dispatch(time.time())
    dispatch["version"] = 4
    dispatch["requested_kernel_timeout_seconds"] = 6000
    job = _job(monkeypatch, _write_receipts(tmp_path, dispatch))
    assert "100 min ceiling" in job["detail"]
    assert "2h ceiling" not in job["detail"]


def test_mismatched_provider_receipt_does_not_rebind_dispatch(monkeypatch, tmp_path):
    now = time.time()
    dispatch = _dispatch(now - 5)
    provider = {
        "observed_unix": now,
        "kernel_id": ACTUAL_ID + "-other",
        "version": 1,
        "provider_status": "COMPLETE",
        "model_readiness": "ready",
        "outputs_available": True,
    }
    dispatch_path = _write_receipts(tmp_path, dispatch, provider)

    job = _job(monkeypatch, dispatch_path)

    assert job["status"] == "running"
    assert job["provider_status"] == "RUNNING"
    assert job["provider_status_receipt_matches_dispatch"] is False
    assert job["provider_status_source"] == str(dispatch_path)
    assert job["outputs_available"] is False
    assert job["model_readiness"] == "not_yet_observed"


def test_old_provider_observation_is_explicitly_stale(monkeypatch, tmp_path):
    dispatch_path = _write_receipts(
        tmp_path,
        _dispatch(time.time() - MODULE.KAGGLE_PROVIDER_STALE_SECONDS - 1),
    )

    job = _job(monkeypatch, dispatch_path)

    assert job["status"] == "stale"
    assert job["observation_stale"] is True
    assert job["provider_status_stale"] is True
    assert "STALE" in job["phase"]
    assert "STALE" in job["detail"]
    assert "refresh required" in job["phase"]


def test_terminal_diagnostic_error_overrides_provider_complete(monkeypatch, tmp_path):
    now = time.time()
    dispatch = _dispatch(now - 5)
    dispatch_path = _write_receipts(tmp_path, dispatch)
    receipt_path = dispatch_path.parent / "FINAL_RECEIPT.json"
    receipt_path.write_text(
        json.dumps(
            {
                "status": "error",
                "error": "RuntimeError: Landlock ABI 4 is required (observed 0)",
                "server": {"stopped_unix": now},
                "official_score_available": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    provider = {
        "observed_unix": now,
        "kernel_id": ACTUAL_ID,
        "version": 1,
        "provider_status": "COMPLETE",
        "diagnostic_status": "terminal",
        "error": "RuntimeError: Landlock ABI 4 is required (observed 0)",
        "receipt_path": str(receipt_path),
        "model_readiness": "not_yet_observed",
        "outputs_available": False,
    }
    (dispatch_path.parent / "PROVIDER_STATUS.json").write_text(
        json.dumps(provider) + "\n", encoding="utf-8"
    )

    job = _job(monkeypatch, dispatch_path)

    assert job["provider_status"] == "COMPLETE"
    assert job["status"] == "failed"
    assert job["phase"] == "Kaggle diagnostic FAILED · infrastructure error"
    assert "Landlock ABI 4" in job["detail"]
    assert job["diagnostic_status"] == "terminal"
    assert job["diagnostic_receipt_status"] == "error"
    assert job["diagnostic_receipt_version_bound"] is True
    assert job["outputs_available"] is False
    assert job["official_score_available"] is False
    assert job["finished_unix"] == now


def test_bound_terminal_host_score_is_local_and_budget_censored(monkeypatch, tmp_path):
    now = time.time()
    dispatch = _dispatch(now - MODULE.KAGGLE_PROVIDER_STALE_SECONDS - 1)
    dispatch_path = _write_receipts(tmp_path, dispatch)
    task_ids = [f"task-{index:02d}" for index in range(15)]
    panel_hash = "panel-hash"
    receipt_path = dispatch_path.parent / "FINAL_RECEIPT.json"
    receipt_path.write_text(
        json.dumps(
            {
                "run_id": "kaggle-run-v1",
                "status": "public_phase_budget_censored",
                "public_task_ids": task_ids,
                "panels": {"public": {"sha256": panel_hash, "task_count": 15}},
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    receipt_hash = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    host_score_path = dispatch_path.parent / "HOST_SCORE.json"
    host_score_path.write_text(
        json.dumps(
            {
                "schema": "opencode-kaggle-l4-host-score-v1",
                "run_id": "kaggle-run-v1",
                "panel": {
                    "sha256": panel_hash,
                    "receipt_hash": panel_hash,
                    "task_count": 15,
                    "task_ids": task_ids,
                },
                "source_hashes": {"panel": panel_hash, "receipt": receipt_hash},
                "scores": {
                    "official_top1_points": 5.5,
                    "official_top2_points": 5.5,
                    "official_top1_rate": 5.5 / 15,
                    "official_top2_rate": 5.5 / 15,
                },
                "coverage": {"expected_tasks": 15, "expected_queries": 23},
                "records": {
                    "record_count": 7,
                    "recorded_query_count": 7,
                    "recorded_task_ids": task_ids[:6],
                },
                "run_outcome": {
                    "budget_censored": True,
                    "infrastructure_failure": False,
                },
                "host_scoring": {
                    "external_competition_score": False,
                    "scope": "visible Kaggle diagnostic artifact; not Kaggle publicScore/privateScore",
                },
                "score_status": "host_scored",
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    provider = {
        "observed_unix": now - MODULE.KAGGLE_PROVIDER_STALE_SECONDS - 1,
        "kernel_id": ACTUAL_ID,
        "version": 1,
        "provider_status": "COMPLETE",
        "diagnostic_status": "public_phase_budget_censored",
        "receipt_path": str(receipt_path),
        "host_score_path": str(host_score_path),
        "model_readiness": "admission_passed",
        "outputs_available": True,
    }
    (dispatch_path.parent / "PROVIDER_STATUS.json").write_text(
        json.dumps(provider) + "\n", encoding="utf-8"
    )

    job = _job(monkeypatch, dispatch_path)

    assert job["status"] == "budget_censored"
    assert job["provider_status"] == "COMPLETE"
    assert job["provider_status_stale"] is False
    assert job["observation_stale"] is False
    assert job["host_score_binding_valid"] is True
    assert job["host_score_available"] is True
    assert job["host_score_top1_points"] == 5.5
    assert job["host_score_top2_points"] == 5.5
    assert job["host_score_recorded_tasks"] == 6
    assert job["host_score_recorded_queries"] == 7
    assert job["host_score_censored_tasks"] == 9
    assert job["completed_tasks"] == 6
    assert job["score_available"] is True
    assert job["official_score_available"] is False
    assert job["arc_score"] is None
    assert "BUDGET CENSORED" in job["phase"]
    assert "host-scored top-1/top-2 5.50/5.50 points / 15" in job["detail"]
    assert "local diagnostic only" in job["detail"]

    invalid_score = json.loads(host_score_path.read_text())
    invalid_score["source_hashes"]["receipt"] = "wrong-receipt"
    host_score_path.write_text(json.dumps(invalid_score) + "\n", encoding="utf-8")
    rejected = _job(monkeypatch, dispatch_path)
    assert rejected["host_score_binding_valid"] is False
    assert rejected["score_available"] is False
    assert rejected["status"] == "stale"
