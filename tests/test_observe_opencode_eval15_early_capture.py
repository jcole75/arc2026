from __future__ import annotations

import json
from pathlib import Path

from scripts import observe_opencode_eval15_pair as observer
from scripts.score_native_pair_early_capture_20260909 import ArmConfig


def _config(tmp_path: Path, arm: str = "control") -> ArmConfig:
    arm_dir = tmp_path / arm
    arm_dir.mkdir(parents=True)
    config_path = arm_dir / "CONFIG.json"
    config_path.write_text("{}\n", encoding="utf-8")
    return ArmConfig(
        arm=arm,
        config_path=config_path,
        config_sha256="a" * 64,
        run_id=f"run-{arm}",
        execution_id="v1",
        stage="text",
        plan_path=tmp_path / f"{arm}-plan.json",
        plan_sha256="b" * 64,
        challenges_path=tmp_path / f"{arm}-challenges.json",
        challenge_sha256="c" * 64,
        archive_root=tmp_path / f"{arm}-archive",
        output_root=tmp_path / f"{arm}-output",
    )


def _launch(config: ArmConfig, pid: int = 123) -> list[str]:
    argv = [
        "/usr/bin/python3", "-u",
        "/home/jcole75/arc2026/scripts/capture_registered_arc_candidates_20260909.py",
        "--config", str(config.config_path),
    ]
    (config.config_path.parent / observer.EARLY_CAPTURE_WATCH_LAUNCH_FILENAME).write_text(
        json.dumps({
            "pid": pid,
            "argv": argv,
            "role": config.arm,
            "config_sha256": config.config_sha256,
            "remote_writes": False,
            "query_labels_read": False,
        }) + "\n",
        encoding="utf-8",
    )
    return argv


def _fake_proc(proc_root: Path, pid: int, argv: list[str]) -> Path:
    path = proc_root / str(pid)
    path.mkdir(parents=True)
    cmdline = path / "cmdline"
    cmdline.write_bytes(b"\0".join(item.encode() for item in argv) + b"\0")
    return cmdline


def test_terminal_wait_requires_exact_registered_live_watcher_and_handles_exit(tmp_path):
    config = _config(tmp_path)
    proc_root = tmp_path / "proc"
    argv = _launch(config)
    cmdline = _fake_proc(proc_root, 123, argv)
    assert observer._registered_early_capture_watcher_alive(config, proc_root=proc_root)

    now = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds
        cmdline.write_bytes(b"")

    result = observer._wait_for_registered_early_capture_watcher(
        config,
        sleep=sleep,
        monotonic=lambda: now[0],
        proc_root=proc_root,
        poll_seconds=0.1,
        max_wait_seconds=2.0,
    )
    assert result["status"] == "waited"
    assert result["reason"] == "exact_watcher_exited"
    assert sleeps == [0.1]


def test_terminal_wait_does_not_delay_on_missing_or_mismatched_handle(tmp_path):
    config = _config(tmp_path)
    proc_root = tmp_path / "proc"
    sleeps = []
    result = observer._wait_for_registered_early_capture_watcher(
        config, sleep=lambda seconds: sleeps.append(seconds), proc_root=proc_root,
    )
    assert result["status"] == "not_waited"
    assert sleeps == []

    argv = _launch(config)
    _fake_proc(proc_root, 123, argv)
    launch_path = config.config_path.parent / observer.EARLY_CAPTURE_WATCH_LAUNCH_FILENAME
    launch = json.loads(launch_path.read_text())
    launch["config_sha256"] = "d" * 64
    launch_path.write_text(json.dumps(launch))
    assert not observer._registered_early_capture_watcher_alive(config, proc_root=proc_root)


def test_early_score_projection_isolated_to_selected_arm_control_root(tmp_path, monkeypatch):
    control = _config(tmp_path / "control-root", "control")
    treatment = _config(tmp_path / "treatment-root", "treatment")
    calls = []

    def fake_score(config, *, solutions_path=None, generated_unix=None):
        calls.append((config.arm, config.output_root, Path(solutions_path)))
        return {"status": "ok", "arm": config.arm, "curve": []}

    monkeypatch.setattr(observer, "_score_early_capture", fake_score)
    first = observer._attach_early_capture_score(
        {"status": "running"}, control, control=control.config_path.parent,
        solutions_path=tmp_path / "solutions.json",
    )
    second = observer._attach_early_capture_score(
        {"status": "running"}, treatment, control=treatment.config_path.parent,
        solutions_path=tmp_path / "solutions.json",
    )
    assert [call[0] for call in calls] == ["control", "treatment"]
    assert first["early_capture"]["control"]["arm"] == "control"
    assert second["early_capture"]["treatment"]["arm"] == "treatment"
    assert json.loads((control.config_path.parent / "live_score/LIVE_SCORE.json").read_text())["early_capture"]["control"]["arm"] == "control"
    assert json.loads((treatment.config_path.parent / "live_score/LIVE_SCORE.json").read_text())["early_capture"]["treatment"]["arm"] == "treatment"
    assert not (control.config_path.parent / "live_score/LIVE_SCORE.json").read_text().find("treatment") >= 0
    assert not (treatment.config_path.parent / "live_score/LIVE_SCORE.json").read_text().find("control") >= 0
