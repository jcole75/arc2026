import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time


REPO = Path(__file__).resolve().parents[1]


_CHILD = textwrap.dedent(
    r'''
    import json
    import os
    from pathlib import Path
    import signal
    import subprocess
    import sys
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from scripts.run_nvarc_opencode_fallback import _hard_stop_owned_opencode_groups

    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    owned = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    (root / "owned_pid").write_text(str(owned.pid), encoding="utf-8")

    # This models a checkpoint already published by the evaluator.
    temporary = root / "prediction.json.tmp"
    temporary.write_text(json.dumps({"status": "saved", "value": 1}) + "\n", encoding="utf-8")
    os.replace(temporary, root / "prediction.json")

    class Harness:
        def terminate_active_opencode_process_groups(self, sig):
            signals = root / "signals.json"
            prior = json.loads(signals.read_text()) if signals.exists() else []
            prior.append(signal.Signals(sig).name)
            signals.write_text(json.dumps(prior), encoding="utf-8")
            try:
                os.killpg(owned.pid, sig)
            except ProcessLookupError:
                pass

    class Protocol:
        harness = Harness()

    protocol = Protocol()
    ready = threading.Event()

    def stubborn_worker():
        ready.set()
        time.sleep(60)

    def hard_stop(signum, _frame):
        _hard_stop_owned_opencode_groups(protocol, signum)

    signal.signal(signal.SIGTERM, hard_stop)
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(stubborn_worker)
        ready.wait()
        (root / "ready").write_text(str(os.getpid()), encoding="utf-8")
        while True:
            time.sleep(0.05)
    '''
)


def _pid_is_running(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()[2]
    except (FileNotFoundError, ProcessLookupError, OSError):
        return False
    return state != "Z"


def test_sigterm_exits_without_waiting_for_executor_and_preserves_owned_boundary(tmp_path):
    child_path = tmp_path / "sigterm_child.py"
    child_path.write_text(_CHILD, encoding="utf-8")
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    run_root = tmp_path / "run"
    environment = {**os.environ, "PYTHONPATH": str(REPO)}
    child = subprocess.Popen(
        [sys.executable, str(child_path), str(run_root)],
        cwd=REPO,
        env=environment,
    )
    try:
        deadline = time.monotonic() + 8
        while not (run_root / "ready").is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (run_root / "ready").is_file()
        os.kill(child.pid, signal.SIGTERM)
        assert child.wait(timeout=6) == 128 + signal.SIGTERM

        assert json.loads((run_root / "prediction.json").read_text()) == {
            "status": "saved",
            "value": 1,
        }
        assert json.loads((run_root / "signals.json").read_text()) == [
            "SIGTERM",
            "SIGKILL",
        ]
        owned_pid = int((run_root / "owned_pid").read_text())
        assert not _pid_is_running(owned_pid)
        assert unrelated.poll() is None
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3)
        if unrelated.poll() is None:
            unrelated.terminate()
            unrelated.wait(timeout=3)
