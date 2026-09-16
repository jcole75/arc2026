from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "teacher_analysis_27b_controller",
    ROOT / "scripts/run_teacher_analysis_to_27b_server_controller.py",
)
assert SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_budget_termination_kills_only_owned_process_group(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "child.pid"
    child_code = (
        "import signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "time.sleep(60)"
    )
    leader_code = (
        "import pathlib, subprocess, sys; "
        "child=subprocess.Popen([sys.executable, '-c', sys.argv[2]], start_new_session=True); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); child.wait()"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c", leader_code, str(child_pid_file), child_code],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 3
        while not child_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert child_pid_file.exists()
        details = MODULE.terminate_owned_process_group(leader, grace=0.2)
        assert details["term_sent"] is True
        assert details["kill_sent"] is True
        assert details["group_gone"] is True
        assert leader.poll() is not None
    finally:
        if leader.poll() is None:
            MODULE.terminate_owned_process_group(leader, grace=0.1)


def test_budget_monitor_returns_censored_and_keeps_incremental_file(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.json"
    command = [
        sys.executable,
        "-c",
        "from pathlib import Path; import sys, time; "
        "Path(sys.argv[1]).write_text('{\"checkpoint\": true}'); time.sleep(60)",
        str(checkpoint),
    ]
    log_path = tmp_path / "coder.log"
    returncode, details = MODULE._run_coder_with_budget(
        command, log_path, cutoff_unix=time.time() + 0.2
    )
    assert details["budget_censored"] is True
    assert details["process_group_cleanup"]["group_gone"] is True
    assert returncode is not None
    assert checkpoint.read_text() == '{"checkpoint": true}'
