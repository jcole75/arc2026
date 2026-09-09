import hashlib
import importlib.util
import json
from pathlib import Path
import time


ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "observe_rlm_all9b",
    ROOT / "scripts/observe_opencode_rlm_all9b_training15.py",
)
all9b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(all9b)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def setup_control(tmp_path, *, dispatch=False, challenge_hash=None, model="Qwen3.5-9B BF16"):
    control = tmp_path / "eval_out" / all9b.RUN_ID
    bundle = control / "bundle"
    bundle.mkdir(parents=True)
    challenge_source = ROOT / "eval_out/opencode_rlm_training15_20260907/bundle/challenges.json"
    challenge_bytes = challenge_source.read_bytes()
    (bundle / "challenges.json").write_bytes(challenge_bytes)
    challenges = json.loads(challenge_bytes)
    actual_hash = hashlib.sha256(challenge_bytes).hexdigest()
    plan = {
        "run_id": all9b.RUN_ID,
        "schema": "opencode-rlm-all9b-gh200-training15-v1",
        "challenge_sha256": challenge_hash or actual_hash,
        "task_ids": list(challenges),
        "model": model,
        "remote_output": "/workspace/all9b",
        "remote_host": "ubuntu@example",
        "remote_port": 40124,
        "ssh_key": "/tmp/test-key",
        "concurrency": 15,
    }
    plan_path = bundle / "PLAN.json"
    write_json(plan_path, plan)
    receipt = {
        "run_id": all9b.RUN_ID,
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "remote_output": "/workspace/all9b",
        "remote_host": "ubuntu@example",
        "remote_port": 40124,
        "ssh_key": "/tmp/test-key",
        "dispatched_unix": 123.0,
    }
    if dispatch:
        write_json(control / "DISPATCH_RECEIPT.json", receipt)
    return control, bundle, challenges, plan


def configure(monkeypatch, tmp_path, control, archive):
    monkeypatch.setattr(all9b, "ROOT", tmp_path)
    monkeypatch.setattr(all9b, "CONTROL", control)
    monkeypatch.setattr(all9b, "ARCHIVE", archive)


def test_draft_or_plan_without_matching_dispatch_is_hidden_and_inert(monkeypatch, tmp_path):
    control, _bundle, _challenges, _plan = setup_control(tmp_path)
    archive = tmp_path / "runs" / all9b.RUN_ID
    configure(monkeypatch, tmp_path, control, archive)
    called = []
    monkeypatch.setattr(all9b.vision_observer, "_sync", lambda: called.append(True))

    snapshot = all9b.snapshot()
    result = all9b.sync_once()

    assert snapshot["visible"] is False
    assert snapshot["activated"] is False
    assert snapshot["activation_reason"] == "dispatch_receipt_missing"
    assert result["sync_status"] == "not_synced"
    assert called == []


def test_matching_dispatch_uses_single_text_arm_and_existing_pair_layout(monkeypatch, tmp_path):
    control, bundle, challenges, _plan = setup_control(tmp_path, dispatch=True)
    archive = tmp_path / "runs" / all9b.RUN_ID
    configure(monkeypatch, tmp_path, control, archive)
    # The reused pair observer reads its plan/challenges from the same bundle
    # and can project a queued arm without contacting the remote host.
    snapshot = all9b.snapshot()

    assert snapshot["visible"] is True
    assert snapshot["activated"] is True
    assert snapshot["run"] == "rlmall9b"
    assert snapshot["model"] == "Qwen3.5-9B BF16"
    assert snapshot["source"]["challenge_sha256"] == all9b.EXPECTED_CHALLENGE_SHA256
    assert snapshot["source"]["task_ids"] == list(challenges)
    assert [arm["arm"] for arm in snapshot["arms"]] == ["text"]
    assert all(row["arm"] == "text" for row in snapshot["rows"])
    assert snapshot["status"] == "queued"


def test_wrong_panel_or_model_never_activates(monkeypatch, tmp_path):
    control, _bundle, _challenges, _plan = setup_control(
        tmp_path, dispatch=True, challenge_hash="wrong-panel"
    )
    archive = tmp_path / "runs" / all9b.RUN_ID
    configure(monkeypatch, tmp_path, control, archive)
    assert all9b.snapshot()["activation_reason"] == "challenge_hash_mismatch"

    control2, _bundle2, _challenges2, _plan2 = setup_control(
        tmp_path / "model", dispatch=True, model="Qwen3.8-27B NVFP4"
    )
    configure(monkeypatch, tmp_path / "model", control2, tmp_path / "runs/model")
    assert all9b.snapshot()["activation_reason"] == "model_mismatch"


def test_sync_calls_reused_observer_only_after_receipt(monkeypatch, tmp_path):
    control, _bundle, _challenges, _plan = setup_control(tmp_path, dispatch=True)
    archive = tmp_path / "runs" / all9b.RUN_ID
    configure(monkeypatch, tmp_path, control, archive)
    calls = []
    monkeypatch.setattr(all9b.vision_observer, "_sync", lambda: calls.append("sync"))
    monkeypatch.setattr(all9b.vision_observer, "_score_arm", lambda arm: calls.append(f"score:{arm}"))
    monkeypatch.setattr(all9b.vision_observer, "snapshot", lambda: {
        "status": "running", "state": {"name": "running", "active": True, "final": False},
        "arms": [{"arm": "text", "vision": False, "status": "running", "rows": [],
                  "completed_tasks": 0, "completed_queries": 0}],
        "rows": [], "expected_tasks": 2, "expected_queries": 2,
        "source": {}, "generated_utc": "now",
    })

    result = all9b.sync_once()

    assert calls == ["sync", "score:text"]
    assert result["sync_status"] == "synced"
    assert result["source_asof_domain"] == "local successful sync observation"
    first_observation = result["sync_observed_unix"]
    assert json.loads((control / "LIVE_STATUS.json").read_text())["run"] == "rlmall9b"

    time.sleep(0.002)
    result2 = all9b.sync_once()
    assert result2["sync_observed_unix"] > first_observation
    assert result2["source_asof_domain"] == "local successful sync observation"


def test_reused_pair_code_is_loaded_into_private_isolated_modules():
    assert all9b.vision_observer.__name__ != "observe_opencode_rlm_vision_pair_training15"
    assert all9b.vision_observer.training_observer.__name__ != "observe_opencode_rlm_training15"
