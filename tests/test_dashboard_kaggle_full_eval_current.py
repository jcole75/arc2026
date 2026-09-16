from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "opencode_dashboard_kaggle_full_eval_test",
    ROOT / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_provider_receipt_is_read_only_and_scoreless(monkeypatch, tmp_path):
    status_path = tmp_path / "PROVIDER_STATUS.json"
    status_path.write_text(json.dumps({
        "run_id": "kaggle-run",
        "status": "RUNNING",
        "kernel_id": "jcole75/opencode-rlm-l4x4-full-eval-c16",
        "version": 1,
        "url": "https://www.kaggle.com/code/jcole75/opencode-rlm-l4x4-full-eval-c16",
        "observed_utc": "2026-09-09T23:00:00Z",
        "concurrency": 16,
        "max_seconds": 7200,
        "scope": "full public eval",
        "no_task_timeout": True,
        "official_top2_points": 99,
    }) + "\n")
    monkeypatch.setattr(MODULE, "KAGGLE_FULL_EVAL_STATUS", status_path)

    payload = MODULE.kaggle_full_eval_snapshot()

    assert payload["provider"] == "Kaggle"
    assert payload["status"] == "RUNNING"
    assert payload["concurrency"] == 16
    assert payload["max_seconds"] == 7200
    assert payload["provider_status_only"] is True
    assert payload["official_score_available"] is False
    assert payload["per_task_progress_available"] is False
    assert "official_top2_points" not in payload


def test_missing_provider_receipt_is_explicitly_unavailable(monkeypatch, tmp_path):
    status_path = tmp_path / "missing" / "PROVIDER_STATUS.json"
    monkeypatch.setattr(MODULE, "KAGGLE_FULL_EVAL_STATUS", status_path)
    payload = MODULE.kaggle_full_eval_snapshot()
    assert payload["status"] == "unavailable"
    assert payload["provider_status_only"] is True
    assert payload["official_score_available"] is False
    assert payload["per_task_progress_available"] is False


def test_http_route_returns_provider_receipt(monkeypatch, tmp_path):
    status_path = tmp_path / "PROVIDER_STATUS.json"
    status_path.write_text(json.dumps({"run_id": "kaggle-run", "status": "QUEUED", "concurrency": 16}) + "\n")
    monkeypatch.setattr(MODULE, "KAGGLE_FULL_EVAL_STATUS", status_path)
    server = MODULE.ThreadingHTTPServer(("127.0.0.1", 0), MODULE.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/kaggle-l4-full-eval-current", timeout=2) as response:
            payload = json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert payload["run_id"] == "kaggle-run"
    assert payload["status"] == "QUEUED"
    assert payload["provider_status_only"] is True
    assert payload["official_score_available"] is False


def test_dashboard_registers_full_eval_provider_card():
    backend = (ROOT / "scripts/serve_opencode_encoding_dashboard.py").read_text()
    page = (ROOT / "dashboard/opencode-encodings.html").read_text()
    assert "KAGGLE_FULL_EVAL_STATUS" in backend
    assert "/api/kaggle-l4-full-eval-current" in backend
    assert "/api/kaggle-l4-full-eval-current" in page
    assert "Kaggle · full public evaluation · L4x4" in page
    assert "This is Kaggle provider status, not solver progress." in page
    assert "const sources={all9b:data[0].status==='fulfilled'?data[0].value:null" in page
