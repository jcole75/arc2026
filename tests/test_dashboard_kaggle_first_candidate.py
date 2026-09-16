"""Focused tests for the root-polled Kaggle feasibility dashboard card."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import threading
import time


SPEC = importlib.util.spec_from_file_location(
    "dashboard_kaggle_first_candidate_test_module",
    Path(__file__).parents[1] / "scripts/dashboard_local_research_status.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def test_running_card_is_api_only_and_preserves_vast_path(monkeypatch, tmp_path):
    root = tmp_path / "kaggle"
    status_path = root / "KAGGLE_STATUS.json"
    push_path = root / "PUSH_RECEIPT.json"
    _write(status_path, {
        "run_id": "opencode_kaggle_first_candidate_thinking_repair_feasibility_20260910",
        "kernel_id": "jcole75/opencode-first-candidate-l4-feasibility",
        "version": 1,
        "observed_unix": time.time(),
        "status": "running",
        "actual_gpu_telemetry_available": False,
        "score_available": False,
        "public_only": True,
        "max_total_seconds": 1800,
        "concurrency": 15,
        "task_count": 15,
        "query_count": 23,
    })
    _write(push_path, {
        "machine_shape": "NvidiaL4",
        "notebook_accelerator": "nvidiaL4",
        "is_private": True,
        "enable_internet": False,
        "saved_version": 1,
    })
    monkeypatch.setattr(MODULE, "KAGGLE_FIRST_CANDIDATE_STATUS", status_path)
    monkeypatch.setattr(MODULE, "KAGGLE_FIRST_CANDIDATE_PUSH", push_path)
    job = MODULE._kaggle_first_candidate_job()

    assert job["status"] == "running"
    assert "Kaggle API RUNNING" in job["phase"]
    assert "actual GPU telemetry not observed" in job["phase"]
    assert "fixed public random15" in job["detail"]
    assert "c15" in job["detail"]
    assert "30-minute startup-inclusive cap" in job["detail"]
    assert "no competition submission" in job["detail"]
    assert job["actual_gpu_telemetry_available"] is False
    assert job["score_available"] is False
    assert job["official_score_available"] is False
    assert job["public_only"] is True
    assert job["competition_submission"] is False
    assert job["machine_shape"] == "NvidiaL4"
    assert job["provider_status_only"] is True


def test_stale_provider_status_is_not_projected_as_running(monkeypatch, tmp_path):
    status_path = tmp_path / "KAGGLE_STATUS.json"
    _write(status_path, {
        "run_id": "opencode_kaggle_first_candidate_thinking_repair_feasibility_20260910",
        "kernel_id": "jcole75/opencode-first-candidate-l4-feasibility",
        "observed_unix": time.time() - MODULE.KAGGLE_FIRST_CANDIDATE_STALE_SECONDS - 1,
        "status": "running",
        "actual_gpu_telemetry_available": False,
        "score_available": False,
        "public_only": True,
        "max_total_seconds": 1800,
        "concurrency": 15,
        "task_count": 15,
        "query_count": 23,
    })
    monkeypatch.setattr(MODULE, "KAGGLE_FIRST_CANDIDATE_STATUS", status_path)
    monkeypatch.setattr(MODULE, "KAGGLE_FIRST_CANDIDATE_PUSH", tmp_path / "missing.json")
    job = MODULE._kaggle_first_candidate_job()

    assert job["status"] == "stale"
    assert job["provider_status"] == "RUNNING"
    assert job["provider_status_stale"] is True
    assert "refresh required" in job["phase"]


def test_local_snapshot_serves_current_cards_while_history_refreshes(monkeypatch):
    started = threading.Event()

    monkeypatch.setattr(
        MODULE,
        "_vast_first_candidate_job",
        lambda: {"id": "vast-l4-first-candidate", "status": "running"},
    )
    monkeypatch.setattr(
        MODULE,
        "_kaggle_first_candidate_job",
        lambda: {"id": "kaggle-first-candidate-feasibility", "status": "running"},
    )

    def slow_historical_refresh():
        started.set()
        time.sleep(0.2)
        return {
            "generated_utc": "full",
            "jobs": [
                {"id": "kaggle-first-candidate-feasibility", "status": "running"},
                {"id": "old-history", "status": "complete"},
            ],
            "status": "ok",
        }

    monkeypatch.setattr(MODULE, "_build_local_research_snapshot", slow_historical_refresh)
    MODULE._cache = None
    MODULE._cached_at = 0
    MODULE._refreshing = False
    try:
        began = time.monotonic()
        snapshot = MODULE.local_research_snapshot()
        elapsed = time.monotonic() - began
        assert elapsed < 0.5
        assert snapshot["historical_refresh_pending"] is True
        assert {job["id"] for job in snapshot["jobs"]} == {
            "vast-l4-first-candidate",
            "kaggle-first-candidate-feasibility",
        }
        assert started.wait(0.5)
        deadline = time.monotonic() + 1
        while MODULE._refreshing and time.monotonic() < deadline:
            time.sleep(0.01)
        assert MODULE._refreshing is False
        assert any(job["id"] == "old-history" for job in MODULE._cache["jobs"])
        assert MODULE._cache["historical_refresh_pending"] is False
    finally:
        MODULE._cache = None
        MODULE._cached_at = 0
        MODULE._refreshing = False


def test_terminal_host_score_is_visible_and_does_not_expire(monkeypatch, tmp_path):
    run_id = 'opencode_kaggle_first_candidate_thinking_repair_feasibility_v3_20260910'
    status = tmp_path / 'KAGGLE_STATUS.json'
    _write(status, {'run_id': run_id, 'status': 'COMPLETE', 'observed_unix': 1,
                    'concurrency': 15, 'task_count': 15, 'query_count': 23})
    score = {'run_id': run_id, 'model_score_valid': True,
             'expected_tasks': 15, 'expected_queries': 23,
             'official_top1_points': 0, 'official_top2_points': 0,
             'completed_tasks': 0, 'status': 'budget_censored',
             'pipeline_startup_inclusive_seconds': 1670.9116}
    _write(tmp_path / 'HOST_FINAL_SCORE.json', score)
    monkeypatch.setattr(MODULE, 'KAGGLE_FIRST_CANDIDATE_STATUS', status)
    monkeypatch.setattr(MODULE, 'KAGGLE_FIRST_CANDIDATE_PUSH', tmp_path / 'missing')
    job = MODULE._kaggle_first_candidate_job()
    assert job['status'] == 'complete'
    assert job['score_available'] and not job['official_score_available']
    assert job['official_top2_points'] == 0
    assert 'top 2 0/15' in job['phase']
    assert '27.85 minutes' in job['detail']
    assert not job['provider_status_stale']
    score['run_id'] = 'different-run'
    _write(tmp_path / 'HOST_FINAL_SCORE.json', score)
    job = MODULE._kaggle_first_candidate_job()
    assert not job['score_available']
    assert job['official_top2_points'] is None
