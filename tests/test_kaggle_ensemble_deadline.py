import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil
import pytest

from scripts.kaggle_ensemble_deadline import run_bounded_stage


def alive(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def test_deadline_kills_term_ignoring_tree_and_preserves_committed_output(tmp_path):
    committed = {'task': [{'attempt_1': [[1]], 'attempt_2': [[2]]}]}
    child = tmp_path / 'child.py'
    child.write_text('import signal,time\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\nwhile True: time.sleep(.05)\n')
    parent = tmp_path / 'parent.py'
    parent.write_text(
        'import json,signal,subprocess,sys,time\nfrom pathlib import Path\n'
        'signal.signal(signal.SIGTERM,signal.SIG_IGN)\n'
        f'child=subprocess.Popen([sys.executable,{str(child)!r}],start_new_session=True)\n'
        'Path("child.pid").write_text(str(child.pid))\n'
        f'Path("submission.json").write_text({json.dumps(committed)!r})\n'
        'while True: time.sleep(.05)\n')
    other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    observations = []
    try:
        started = time.monotonic()
        result = run_bounded_stage([sys.executable, str(parent)], cwd=tmp_path,
            deadline=time.time()+1, grace_seconds=.2, poll_seconds=.05,
            progress=lambda: observations.append((tmp_path/'submission.json').exists()),
            receipt_path=tmp_path/'receipt.json')
        assert time.monotonic()-started < 4
        assert result['timed_out'] is True
        assert result['returncode'] == -signal.SIGKILL
        assert result['survivors'] == []
        assert not alive(int((tmp_path/'child.pid').read_text()))
        assert other.poll() is None
        assert json.loads((tmp_path/'submission.json').read_text()) == committed
        assert any(observations)
        assert json.loads((tmp_path/'receipt.json').read_text()) == result
    finally:
        other.terminate(); other.wait(timeout=5)
        if (tmp_path/'child.pid').exists():
            pid=int((tmp_path/'child.pid').read_text())
            if alive(pid): psutil.Process(pid).kill()


def test_expired_stage_does_not_launch(tmp_path):
    result = run_bounded_stage(['does-not-exist'], deadline=time.time()-1,
                               receipt_path=tmp_path/'receipt.json')
    assert result['status'] == 'skipped'
    assert result['timed_out']


def test_normal_exit_and_progress_failure_cleanup(tmp_path):
    result = run_bounded_stage([sys.executable,'-c','pass'], deadline=time.time()+5,
                               grace_seconds=.1,poll_seconds=.05)
    assert not result['timed_out']
    assert result['returncode'] == 0
    def fail():
        raise ValueError('publish failed')
    with pytest.raises(ValueError, match='publish failed'):
        run_bounded_stage([sys.executable,'-c','import time;time.sleep(30)'],
                          deadline=time.time()+5, progress=fail, grace_seconds=.1,
                          receipt_path=tmp_path/'failed.json')
    receipt=json.loads((tmp_path/'failed.json').read_text())
    assert receipt['returncode'] in (-signal.SIGTERM,-signal.SIGKILL)
    assert receipt['survivors'] == []
