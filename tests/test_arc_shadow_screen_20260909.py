from __future__ import annotations

import json
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_arc_shadow_screen_20260909.py"
spec = importlib.util.spec_from_file_location("arc_shadow_screen_20260909", SCRIPT)
screen = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(screen)


class _Handler(BaseHTTPRequestHandler):
    response_factory = None
    requests = []
    paths = []
    lock = threading.Lock()

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        with self.lock:
            self.requests.append(body)
            self.paths.append(self.path)
            response = type(self).response_factory(body, len(self.requests))
        payload = json.dumps(response["body"]).encode("utf-8")
        self.send_response(response.get("status", 200))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        return


@pytest.fixture
def http_server():
    _Handler.requests = []
    _Handler.paths = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def _panel():
    return {
        "task-a": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}, {"input": [[4]]}],
        },
        "task-b": {
            "train": [{"input": [[5]], "output": [[6]]}],
            "test": [{"input": [[7]]}],
        },
    }


def _config(tmp_path, server, *, global_budget=None):
    screen.ARTIFACT_ROOT = tmp_path.resolve()
    root = tmp_path / "artifact"
    root.mkdir()
    artifact = root / "panel" / "challenges.json"
    artifact.parent.mkdir()
    artifact.write_text(json.dumps(_panel()), encoding="utf-8")
    return root / "CONFIG.json", {
        "schema": screen.SCHEMA,
        "status": "prepared",
        "shadow_only": True,
        "solver_code_executed": False,
        "query_outputs_read": False,
        "task_ids": ["task-a", "task-b"],
        "task_count": 2,
        "query_count": 3,
        "panel_source": "fixture-only",
        "panel_artifact": "panel/challenges.json",
        "panel_sha256": screen.sha256_file(artifact),
        "model": "fixture-model",
        "base_url": f"http://127.0.0.1:{server.server_port}",
        "hardware": "GH200",
        "seed": 20260909,
        "concurrency": 15,
        "concurrency_reference": 15,
        "max_candidates_per_query": 2,
        "task_budget_seconds": 10.0,
        "global_budget_seconds": global_budget,
        "max_tokens": 128,
        "temperature": 0.0,
        "top_p": 1.0,
        "enable_thinking": True,
        "request_timeout_seconds": 2.0,
        "api_key_env": None,
        "response_format": {"type": "json_object"},
        "target_semantics": screen.TARGET_SEMANTICS,
        "output_root": str(root),
    }


def _write_config(path, config):
    path.write_text(json.dumps(config), encoding="utf-8")


def _estimate_body(*, finish_reason="stop", extra=False):
    estimate = {
        "solve_probability": 0.5,
        "expected_seconds": 3,
        "rule_hypothesis": "copy the demonstrated relation",
        "uncertainty": "small panel",
    }
    if extra:
        estimate["extra"] = "reject"
    return {
        "id": "fixture",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": json.dumps(estimate)},
            "finish_reason": finish_reason,
        }],
        "usage": {"prompt_tokens": 90, "completion_tokens": 18, "total_tokens": 108},
    }


def test_visible_prompt_contains_only_label_safe_fields():
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]], "output": [[777777]]}],
    }
    prompt = screen.visible_prompt(
        task,
        task_budget_seconds=1050.266322,
        model="qwen38-nvfp4",
        hardware="GH200",
        concurrency_reference=15,
        max_candidates_per_query=2,
    )
    assert "777777" not in prompt
    assert "Training pair 1 output" in prompt
    assert "Query input 1" in prompt
    assert "Python REPL" in prompt
    assert "solve_probability" in prompt
    assert "1050.266322 seconds" in prompt
    assert "GH200" in prompt
    assert "c15" in prompt
    assert "at most 2 candidate answers" in prompt


def test_base_url_accepts_origin_or_v1_and_normalizes_once():
    assert screen._validate_base_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000"
    assert screen._validate_base_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000"
    with pytest.raises(screen.ScreenError, match="only an origin"):
        screen._validate_base_url("http://127.0.0.1:8000/proxy")


def test_prepare_rejects_noncanonical_panel_and_artifact_outside_8t(tmp_path):
    wrong_panel = tmp_path / "wrong.json"
    wrong_panel.write_text("{}", encoding="utf-8")
    with pytest.raises(screen.ScreenError, match="fixed development panel"):
        screen.prepare_config(
            panel_path=wrong_panel,
            panel_sha256="0" * 64,
            output_root=tmp_path / "artifact",
            model="m",
            base_url="http://127.0.0.1:1",
            seed=1,
            task_budget_seconds=5,
        )
    with pytest.raises(screen.ScreenError, match="under"):
        screen._require_artifact_path(tmp_path / "artifact", "output_root")


def test_success_receipts_are_atomic_complete_and_preserve_panel_order(tmp_path, http_server):
    _Handler.response_factory = lambda _body, _n: {"body": _estimate_body()}
    config_path, config = _config(tmp_path, http_server)
    # Exercise the caller form used by the original frozen screen configs.
    config["base_url"] += "/v1"
    _write_config(config_path, config)
    summary = screen.run_config(config_path)
    root = Path(config["output_root"])
    assert summary["status"] == "complete"
    assert summary["task_order"] == ["task-a", "task-b"]
    assert summary["complete_count"] == 2
    assert summary["abstain_count"] == 0
    assert summary["full_token_lower_bounds"] == {
        "prompt_tokens": 180,
        "completion_tokens": 36,
        "total_tokens": 216,
    }
    assert len(_Handler.requests) == 2
    assert _Handler.paths == ["/v1/chat/completions"] * 2
    for request in _Handler.requests:
        prompt = request["messages"][0]["content"]
        assert "10.000000 seconds" in prompt
        assert "GH200" in prompt
        assert "c15" in prompt
        assert "at most 2 candidate answers" in prompt
    for task_id in ("task-a", "task-b"):
        receipt = json.loads((root / "tasks" / task_id / "RECEIPT.json").read_text())
        assert receipt["status"] == "complete"
        assert receipt["finish_reason"] == "stop"
        assert receipt["request_seed"] == 20260909
        assert receipt["prompt"]
        assert receipt["response_payload"]["usage"]["total_tokens"] == 108
        assert receipt["estimate"]["solve_probability"] == 0.5
        assert receipt["total_tokens_lower_bound"] == 108
    assert (root / "GLOBAL_STARTED_UNIX").is_file()
    assert (root / "GLOBAL_ENDED_UNIX").is_file()
    assert json.loads((root / "RUN_STATUS.json").read_text())["status"] == "complete"


def test_truncation_http_error_and_malformed_output_abstain(tmp_path, http_server):
    def response(_body, number):
        if number == 1:
            return {"body": _estimate_body(finish_reason="length")}
        if number == 2:
            return {"status": 500, "body": {"error": {"message": "fixture failure"}}}
        return {"body": _estimate_body(extra=True)}

    _Handler.response_factory = response
    config_path, config = _config(tmp_path, http_server)
    _write_config(config_path, config)
    summary = screen.run_config(config_path)
    assert summary["complete_count"] == 0
    assert summary["abstain_count"] == 2
    root = Path(config["output_root"])
    receipts = [
        json.loads((root / "tasks" / task_id / "RECEIPT.json").read_text())
        for task_id in ("task-a", "task-b")
    ]
    assert all(item["status"] == "abstain" for item in receipts)
    assert {item["finish_reason"] for item in receipts} <= {"length", None}
    assert any("http_500" in (item["error"] or "") for item in receipts) or any(
        "finish_reason" in (item["error"] or "") for item in receipts
    )


def test_out_of_budget_estimate_abstains_without_clamping(tmp_path, http_server):
    def response(_body, _number):
        body = _estimate_body()
        estimate = json.loads(body["choices"][0]["message"]["content"])
        estimate["expected_seconds"] = 999
        body["choices"][0]["message"]["content"] = json.dumps(estimate)
        return {"body": body}

    _Handler.response_factory = response
    config_path, config = _config(tmp_path, http_server)
    config["task_budget_seconds"] = 10.0
    _write_config(config_path, config)
    summary = screen.run_config(config_path)
    assert summary["complete_count"] == 0
    assert all(item["status"] == "abstain" for item in summary["results"])
    for task_id in ("task-a", "task-b"):
        receipt = json.loads((Path(config["output_root"]) / "tasks" / task_id / "RECEIPT.json").read_text())
        assert receipt["estimate"] is None
        assert "task budget" in (receipt["error"] or "")


def test_dry_run_does_not_contact_endpoint(tmp_path, http_server, capsys):
    _Handler.response_factory = lambda _body, _n: {"body": _estimate_body()}
    config_path, config = _config(tmp_path, http_server)
    _write_config(config_path, config)
    rc = screen.main(["dry-run", "--config", str(config_path)])
    assert rc == 0
    assert _Handler.requests == []
    assert json.loads(capsys.readouterr().out)["status"] == "dry_run_valid"
