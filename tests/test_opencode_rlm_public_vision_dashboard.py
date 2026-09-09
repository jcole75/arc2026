"""Receipt and panel binding tests for the public vision single-arm card."""

import hashlib
import importlib.util
import json
from pathlib import Path
import threading
from urllib.request import urlopen


ROOT = Path(__file__).parents[1]
RUN_ID = "opencode_rlm_matched_public_vision_random15_20260908"


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def dashboard_module():
    spec = importlib.util.spec_from_file_location(
        "public_vision_dashboard_test_module",
        ROOT / "scripts/serve_opencode_encoding_dashboard.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(tmp_path: Path, *, receipt=True, wrong_challenge=False):
    control = tmp_path / "eval_out" / RUN_ID
    task_ids = ["task-a", "task-b"]
    challenges = {
        "task-a": {"train": [], "test": [{"input": [[0]]}]},
        "task-b": {"train": [], "test": [{"input": [[1]]}]},
    }
    challenge_path = control / "challenges.json"
    write_json(challenge_path, challenges)
    plan = {
        "run_id": RUN_ID,
        "public_eval_single_arm": True,
        "public_eval_vision_single_arm": True,
        "public_eval_comparison": False,
        "arms": [{"name": "vision_public", "vision": True, "presentation": "text+image"}],
        "model": "Qwen3.8-27B NVFP4",
        "panel": "random15",
        "task_ids": task_ids,
        "task_count": 2,
        "query_count": 2,
        "concurrency": 15,
        "challenge_sha256": hashlib.sha256(challenge_path.read_bytes()).hexdigest(),
        "remote_output": "/workspace/public-vision",
        "known_training_collection_overlap_ids": ["task-a"],
        "exposure_limitation": "one prior training overlap disclosed",
    }
    plan_path = control / "PLAN.json"
    write_json(plan_path, plan)
    if receipt:
        write_json(control / "DISPATCH_RECEIPT.json", {
            "run_id": RUN_ID,
            "controller_pid": 1234,
            "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
            "challenge_sha256": ("wrong" if wrong_challenge else plan["challenge_sha256"]),
            "remote_output": plan["remote_output"],
        })
    return control, plan_path, challenge_path, plan, task_ids


def test_public_vision_is_prepared_without_dispatch_receipt(monkeypatch, tmp_path):
    module = dashboard_module()
    control, _plan_path, _challenge_path, _plan, _ids = fixture(tmp_path, receipt=False)
    monkeypatch.setattr(module, "RLM_PUBLIC_VISION_EVAL_CONTROL", control)
    monkeypatch.setattr(module, "RLM_PUBLIC_VISION_EVAL_ARCHIVE", tmp_path / "archive")

    payload = module.rlm_public_vision_eval_snapshot()

    assert payload["status"] == "prepared"
    assert payload["scope"] == "PUBLIC EVALUATION"
    assert payload["dispatch_receipt_present"] is False
    assert payload["dispatch_receipt_valid"] is False
    assert payload["receipt_challenge_valid"] is False
    assert payload["official_top2_points"] is None
    assert payload["arms"][0]["name"] == "vision_public"
    assert payload["source"]["query_labels_used_only_host_side"] is True


def test_public_vision_requires_exact_challenge_hash_in_receipt(monkeypatch, tmp_path):
    module = dashboard_module()
    control, _plan_path, _challenge_path, _plan, _ids = fixture(
        tmp_path, receipt=True, wrong_challenge=True,
    )
    monkeypatch.setattr(module, "RLM_PUBLIC_VISION_EVAL_CONTROL", control)
    monkeypatch.setattr(module, "RLM_PUBLIC_VISION_EVAL_ARCHIVE", tmp_path / "archive")

    payload = module.rlm_public_vision_eval_snapshot()

    assert payload["status"] == "prepared"
    assert payload["dispatch_receipt_present"] is True
    assert payload["receipt_plan_valid"] is True
    assert payload["receipt_challenge_valid"] is False
    assert payload["dispatch_receipt_valid"] is False
    assert payload["official_top1_points"] is None


def test_public_vision_projects_queued_and_resolves_runtime_bundle(monkeypatch, tmp_path):
    module = dashboard_module()
    control, plan_path, challenge_path, plan, ids = fixture(tmp_path, receipt=False)
    # The dispatched runtime may supersede the prepared control plan.  The
    # observer must follow the explicit receipt path, never guess a sibling.
    runtime = control / "bundle_public_vision_admission12"
    runtime_plan = dict(plan, max_images=12)
    runtime_challenges = runtime / "challenges.json"
    write_json(runtime_challenges, json.loads(challenge_path.read_text()))
    runtime_plan["challenge_sha256"] = hashlib.sha256(runtime_challenges.read_bytes()).hexdigest()
    runtime_plan_path = runtime / "PLAN.json"
    write_json(runtime_plan_path, runtime_plan)
    write_json(control / "DISPATCH_RECEIPT.json", {
        "run_id": RUN_ID,
        "controller_pid": 5678,
        "plan_sha256": hashlib.sha256(runtime_plan_path.read_bytes()).hexdigest(),
        "challenge_sha256": runtime_plan["challenge_sha256"],
        "runtime_bundle": "bundle_public_vision_admission12",
        "remote_output": runtime_plan["remote_output"],
    })
    write_json(control / "live_score" / "LIVE_SCORE.json", {
        "status": "queued",
        "panel_ids": ids,
        "arms": {"vision_public": {
            "status": "queued", "complete_tasks": 0,
            "official_top1_points": 0.0, "official_top2_points": 0.0,
            "task_rows": [],
        }},
    })
    monkeypatch.setattr(module, "RLM_PUBLIC_VISION_EVAL_CONTROL", control)
    monkeypatch.setattr(module, "RLM_PUBLIC_VISION_EVAL_ARCHIVE", tmp_path / "archive")

    payload = module.rlm_public_vision_eval_snapshot()

    assert payload["status"] == "queued"
    assert payload["dispatch_receipt_valid"] is True
    assert payload["receipt_challenge_valid"] is True
    assert payload["plan_sha256"] == hashlib.sha256(runtime_plan_path.read_bytes()).hexdigest()
    assert payload["model"] == "Qwen3.8-27B NVFP4"
    assert payload["expected_tasks"] == 2
    assert payload["expected_queries"] == 2
    assert payload["official_top2_points"] == 0.0


def test_public_vision_task_detail_uses_host_archive_and_labels(monkeypatch, tmp_path):
    module = dashboard_module()
    control, _plan_path, _challenge_path, _plan, _ids = fixture(tmp_path, receipt=False)
    archive = tmp_path / "archive"
    write_json(control / "LIVE_SCORE.json", {"source": {"archive_root": str(archive)}})
    write_json(archive / "vision_public" / "pilot" / "records.json", {
        "records": [{"task_id": "task-a", "prompt": "board prompt", "content": "solver.py"}],
    })
    write_json(archive / "vision_public" / "pilot" / "submission.json", {
        "task-a": [{"attempt_1": [[1]], "attempt_2": [[0]]}],
    })
    monkeypatch.setattr(module, "RLM_PUBLIC_VISION_EVAL_CONTROL", control)
    monkeypatch.setattr(module, "RLM_PUBLIC_VISION_EVAL_ARCHIVE", archive)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RESEARCH_ARCHIVE_ROOT", tmp_path / "research")

    detail = module.research_task_detail("rlmvisionpublic", "vision_public", "task-a")

    assert detail["task_id"] == "task-a"
    assert detail["arm"] == "vision_public"
    assert detail["rlm_attempts"][0]["attempt_1"] == [[1]]
    assert detail["gold"] is None
    assert "vision_public" in detail["provenance"]


def test_public_vision_live_clock_and_actual_exposure_plan_schema(monkeypatch, tmp_path):
    module = dashboard_module()
    control, plan_path, _, plan, ids = fixture(tmp_path)
    plan['learning_exposure'] = plan.pop('known_training_collection_overlap_ids')
    write_json(plan_path, plan)
    receipt_path = control / 'DISPATCH_RECEIPT.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['plan_sha256'] = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    write_json(receipt_path, receipt)
    archive = tmp_path / 'archive'
    (archive / 'vision_public').mkdir(parents=True)
    (archive / 'vision_public/GLOBAL_STARTED_UNIX').write_text('100')
    write_json(control / 'live_score/LIVE_SCORE.json', {
        'status': 'running', 'panel_ids': ids,
        'generated_utc': '1970-01-01T00:03:20+00:00',
        'arms': {'vision_public': {'status': 'running', 'clock': {}}},
    })
    monkeypatch.setattr(module, 'RLM_PUBLIC_VISION_EVAL_CONTROL', control)
    monkeypatch.setattr(module, 'RLM_PUBLIC_VISION_EVAL_ARCHIVE', archive)
    payload = module.rlm_public_vision_eval_snapshot()
    assert payload['wall_seconds_startup_inclusive'] == 100
    assert payload['source']['known_training_collection_overlap_ids'] == ['task-a']


def test_public_vision_terminal_markers_override_stale_running_score(monkeypatch, tmp_path):
    module = dashboard_module()
    control, _plan_path, _challenge_path, _plan, ids = fixture(tmp_path)
    archive = tmp_path / 'archive'
    arm_archive = archive / 'vision_public'
    arm_archive.mkdir(parents=True)
    (arm_archive / 'TERMINAL').write_text('1788898344.597\n', encoding='utf-8')
    (arm_archive / 'COMPLETED').write_text('1788898344.597\n', encoding='utf-8')
    write_json(arm_archive / 'CLOCK.json', {
        'startup_inclusive_elapsed_seconds': 9820.390563726425,
        'generation_exit_code': 0,
    })
    # The observer has not copied the final 15-task records yet: this is an
    # intentionally stale LIVE_SCORE that still says the run is running.
    write_json(control / 'live_score' / 'LIVE_SCORE.json', {
        'status': 'running',
        'panel_ids': ids,
        'generated_utc': '2026-09-08T20:12:06.531173+00:00',
        'arms': {'vision_public': {
            'status': 'running', 'complete_tasks': 1,
            'official_top1_points': 0.5, 'official_top2_points': 0.5,
            'task_rows': [{'task_id': 'task-a', 'ready': True,
                           'top1_points': 0.5, 'top2_points': 0.5}],
        }},
    })
    monkeypatch.setattr(module, 'RLM_PUBLIC_VISION_EVAL_CONTROL', control)
    monkeypatch.setattr(module, 'RLM_PUBLIC_VISION_EVAL_ARCHIVE', archive)

    payload = module.rlm_public_vision_eval_snapshot()

    assert payload['status'] == 'terminal_incomplete'
    assert payload['state'] == {
        'name': 'terminal_incomplete', 'active': False, 'final': True,
    }
    assert payload['run_terminal'] is True
    assert payload['completed_marker_present'] is True
    assert payload['terminal_observed_unix'] == 1788898344.597
    assert payload['wall_seconds_startup_inclusive'] == 9820.390563726425
    # Preserve the banked score while making the incomplete denominator clear.
    assert payload['official_top2_points'] == 0.5
    assert payload['arms'][0]['status'] == 'terminal_incomplete'


def test_public_vision_http_route_and_html_are_explicit(monkeypatch, tmp_path):
    module = dashboard_module()
    control, _plan_path, _challenge_path, _plan, _ids = fixture(tmp_path, receipt=False)
    monkeypatch.setattr(module, "RLM_PUBLIC_VISION_EVAL_CONTROL", control)
    monkeypatch.setattr(module, "RLM_PUBLIC_VISION_EVAL_ARCHIVE", tmp_path / "archive")
    server = module.ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/gh200-rlm-public-vision-eval15",
            timeout=5,
        ) as response:
            payload = json.loads(response.read())
        assert payload["run"] == "rlmvisionpublic"
        assert payload["status"] == "prepared"
        assert payload["arms"][0]["name"] == "vision_public"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    html = (ROOT / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    assert 'id="rlm-public-vision-eval-current-section"' in html
    assert "/api/gh200-rlm-public-vision-eval15" in html
    assert "vision_public" in html
    assert "deterministic board images" in html
