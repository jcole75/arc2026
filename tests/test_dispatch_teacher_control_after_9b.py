import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("teacher_dispatch", Path(__file__).parents[1]/"scripts/dispatch_teacher_control_after_9b.py")
dispatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatch)


def test_next_run_waits_for_existing_dispatch_owner(tmp_path, monkeypatch):
    path = tmp_path / "shared.lock"
    state = tmp_path / "QUEUE_STATUS.json"
    with path.open("a") as previous, path.open("a") as following:
        dispatch.fcntl.flock(previous, dispatch.fcntl.LOCK_EX | dispatch.fcntl.LOCK_NB)
        waits = []
        def release_previous(seconds):
            waits.append(seconds)
            snapshot = json.loads(state.read_text())
            assert snapshot["status"] == "queued"
            assert snapshot["waiting_dispatch_lock"] is True
            dispatch.fcntl.flock(previous, dispatch.fcntl.LOCK_UN)
        monkeypatch.setattr(dispatch.time, "sleep", release_previous)
        dispatch.acquire_dispatch_lock(following, state, run_id="next")
        assert waits == [15]
        with pytest.raises(BlockingIOError):
            dispatch.fcntl.flock(previous, dispatch.fcntl.LOCK_EX | dispatch.fcntl.LOCK_NB)


@pytest.mark.parametrize("terminal,gpu_busy,expect_launch", [(False, False, False), (True, True, False), (True, False, True)])
def test_launch_requires_terminal_and_empty_gpu(tmp_path, monkeypatch, terminal, gpu_busy, expect_launch):
    predecessor = tmp_path/"previous"
    predecessor.mkdir()
    if terminal:
        (predecessor/"TERMINAL").write_text("100")
    bundle = tmp_path/"next"/"bundle"
    bundle.mkdir(parents=True)
    (bundle/"PLAN.json").write_text("{}")
    (bundle/"SERVER_COMMAND.json").write_text(json.dumps({"validate_argv": ["validate"], "controller_argv": ["controller"]}))
    monkeypatch.setattr(sys, "argv", ["dispatch", "--predecessor", str(predecessor), "--predecessor-pid", "999999999", "--bundle", str(bundle), "--plan-sha256", hashlib.sha256(b"{}").hexdigest()])
    launches = []
    monkeypatch.setattr(dispatch.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(dispatch.subprocess, "check_output", lambda *a, **kw: "1234" if gpu_busy else "")
    def launch(*args, **kw):
        launches.append(args)
        return SimpleNamespace(pid=123, wait=lambda: 0)
    monkeypatch.setattr(dispatch.subprocess, "Popen", launch)
    def end_wait(_):
        raise RuntimeError("test stops waiting; absent PID alone must not dispatch")
    monkeypatch.setattr(dispatch.time, "sleep", end_wait)
    if expect_launch:
        dispatch.main()
    else:
        with pytest.raises(RuntimeError):
            dispatch.main()
    assert bool(launches) == expect_launch
