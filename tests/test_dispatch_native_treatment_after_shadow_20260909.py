from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import dispatch_native_treatment_after_shadow_20260909 as gate


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        path.write_text(value, encoding="utf-8")
    else:
        path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _shadow(tmp_path: Path, *, run_id: str = "shadow-v3", plan: str = "shadow-plan") -> tuple[Path, str]:
    root = tmp_path / "shadow"
    plan_path = root / "PLAN.json"
    _write(plan_path, plan)
    _write(root / "RESULT.json", {"status": "complete", "run_id": run_id})
    (root / "TERMINAL").touch()
    (root / "COMPLETED").touch()
    return root, hashlib.sha256(plan_path.read_bytes()).hexdigest()


def _bundle(tmp_path: Path, *, run_id: str = "native-treatment") -> tuple[Path, str, str]:
    bundle = tmp_path / "bundle"
    _write(bundle / "PLAN.json", {
        "run_id": run_id,
        "remote_bundle": str(bundle),
        "remote_output": str(tmp_path / "remote-output"),
        "python": sys.executable,
        "schema": "test",
    })
    _write(bundle / "scripts/run_rlm_vision_pair.py", "print('stub')\n")
    rows = []
    for path in sorted(bundle.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(bundle)}")
    _write(bundle / "SHA256SUMS", "\n".join(rows) + "\n")
    return bundle, gate.sha256_file(bundle / "PLAN.json"), gate.sha256_file(bundle / "SHA256SUMS")


def _remote_payload(tmp_path: Path, *, run_id: str = "native-treatment") -> tuple[dict[str, object], Path]:
    bundle, plan_sha, manifest_sha = _bundle(tmp_path, run_id=run_id)
    output = tmp_path / "remote-output"
    return {
        "run_id": run_id,
        "remote_bundle": str(bundle),
        "remote_output": str(output),
        "plan_sha256": plan_sha,
        "manifest_sha256": manifest_sha,
        "remote_python": sys.executable,
    }, output


def _config(tmp_path: Path, shadow_root: Path, shadow_sha: str,
            bundle: Path, plan_sha: str, manifest_sha: str) -> tuple[Path, Path]:
    key = tmp_path / "ssh-key"
    key.write_text("test-key\n", encoding="utf-8")
    output = tmp_path / "gate-output"
    config = tmp_path / "CONFIG.json"
    _write(config, {
        "shadow": {"root": str(shadow_root), "run_id": "shadow-v3", "plan_sha256": shadow_sha},
        "target": {
            "run_id": "native-treatment",
            "local_bundle": str(bundle),
            "remote_bundle": str(bundle),
            "remote_output": str(tmp_path / "remote-output"),
            "remote_python": sys.executable,
            "plan_sha256": plan_sha,
            "manifest_sha256": manifest_sha,
        },
        "ssh_host": "test@example.invalid",
        "ssh_key": str(key),
        "output_root": str(output),
    })
    return config, output


def _run_remote_code(payload: dict[str, object], *, dispatch: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-"],
        input=gate.remote_script({**payload, "dispatch": dispatch}, dispatch=dispatch),
        text=True,
        capture_output=True,
        check=False,
    )


def test_shadow_gate_requires_terminal_result_completed_and_hash(tmp_path: Path):
    root, plan_sha = _shadow(tmp_path)
    assert gate.shadow_state(root, run_id="shadow-v3", plan_sha256=plan_sha) == "ready"
    (root / "FAILED").touch()
    assert gate.shadow_state(root, run_id="shadow-v3", plan_sha256=plan_sha) == "error"
    (root / "FAILED").unlink()
    _write(root / "RESULT.json", {"status": "complete", "run_id": "wrong"})
    assert gate.shadow_state(root, run_id="shadow-v3", plan_sha256=plan_sha) == "error"
    _write(root / "RESULT.json", {"status": "complete", "run_id": "shadow-v3"})
    assert gate.shadow_state(root, run_id="shadow-v3", plan_sha256="f" * 64) == "error"


def test_default_waiting_validation_is_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]):
    root, shadow_sha = _shadow(tmp_path)
    (root / "TERMINAL").unlink()
    (root / "COMPLETED").unlink()
    bundle, plan_sha, manifest_sha = _bundle(tmp_path)
    config, output = _config(tmp_path, root, shadow_sha, bundle, plan_sha, manifest_sha)
    monkeypatch.setattr(gate, "ARCHIVE_ROOT", tmp_path)
    assert gate.main(["--config", str(config)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "waiting_for_shadow"
    assert result["run_id"] == "native-treatment"
    assert not (output / "STATUS.json").exists()


def test_remote_probe_rejects_wrong_plan_or_manifest_hash(tmp_path: Path):
    payload, _ = _remote_payload(tmp_path)
    bad_plan = _run_remote_code({**payload, "plan_sha256": "f" * 64})
    assert bad_plan.returncode != 0
    assert "remote target PLAN hash mismatch" in bad_plan.stdout
    bad_manifest = _run_remote_code({**payload, "manifest_sha256": "e" * 64})
    assert bad_manifest.returncode != 0
    assert "remote target SHA256SUMS hash mismatch" in bad_manifest.stdout
    bad_binding = _run_remote_code({**payload, "remote_output": str(tmp_path / "other-output")})
    assert bad_binding.returncode != 0
    assert "remote target PLAN remote_output mismatch" in bad_binding.stdout


def test_remote_probe_rejects_started_marker_and_live_controller(tmp_path: Path):
    payload, output = _remote_payload(tmp_path)
    output.mkdir(parents=True)
    (output / "STARTED").touch()
    started = _run_remote_code(payload)
    assert started.returncode != 0
    assert "STARTED marker" in started.stdout

    (output / "STARTED").unlink()
    proc = subprocess.Popen(
        [sys.executable, "-c", f"import time; print('run_rlm_vision_pair.py {payload['remote_bundle']}'); time.sleep(10)"],
    )
    try:
        live = _run_remote_code(payload)
        assert live.returncode != 0
        assert "target runner already live" in live.stdout
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_remote_probe_rejects_held_runner_lock(tmp_path: Path):
    payload, output = _remote_payload(tmp_path)
    output.mkdir(parents=True)
    lock_path = output / "runner.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        held = _run_remote_code(payload)
        assert held.returncode != 0
        assert "runner.lock is held" in held.stdout
        fcntl.flock(lock, fcntl.LOCK_UN)


def test_remote_duplicate_receipt_is_reused_without_dispatch(tmp_path: Path):
    payload, output = _remote_payload(tmp_path)
    output.mkdir(parents=True)
    receipt = {
        "state": "dispatched",
        "pid": 123,
        "run_id": payload["run_id"],
        "plan_sha256": payload["plan_sha256"],
        "manifest_sha256": payload["manifest_sha256"],
    }
    _write(output / gate.RECEIPT_NAME, receipt)
    duplicate = _run_remote_code(payload)
    assert duplicate.returncode == 0
    result = json.loads(duplicate.stdout)
    assert result["state"] == "duplicate"
    assert result["receipt"]["pid"] == 123


def test_remote_dispatch_executes_frozen_runner_and_writes_unique_receipt(tmp_path: Path):
    payload, output = _remote_payload(tmp_path)
    dispatched = _run_remote_code(payload, dispatch=True)
    assert dispatched.returncode == 0, dispatched.stderr or dispatched.stdout
    result = json.loads(dispatched.stdout)
    assert result["state"] == "dispatched"
    receipt = output / gate.RECEIPT_NAME
    assert receipt.is_file()
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    assert saved["run_id"] == payload["run_id"]
    assert saved["plan_sha256"] == payload["plan_sha256"]
