import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

SCRIPT = Path(__file__).parents[1] / 'scripts/run_budgeted_triage_queue_20260909.py'


@pytest.mark.parametrize('first_status,expected_count', [('natural_complete', 2), ('budget_censored', 2), ('infrastructure_failure', 1)])
def test_queue_resumes_only_its_parked_controller(tmp_path, first_status, expected_count):
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    try:
        os.kill(child.pid, signal.SIGSTOP)
        proc = Path('/proc') / str(child.pid)
        for _ in range(100):
            if 'T' in (proc / 'status').read_text().split('State:')[1].splitlines()[0]:
                break
            time.sleep(.01)
        pause = {'pid': child.pid, 'argv': (proc / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0'), 'start_ticks': (proc / 'stat').read_text().split(') ', 1)[1].split()[19]}
        (tmp_path / 'PAUSED_CONTROLLER.json').write_text(json.dumps(pause))
        supervisor = tmp_path / 'fake_supervisor.py'
        supervisor.write_text("import sys,json,hashlib\nfrom pathlib import Path\nb=Path(sys.argv[sys.argv.index('--bundle')+1]);p=json.loads((b/'PLAN.json').read_text());r=Path(p['output']);r.mkdir();(r/'BUDGET_RESULT.json').write_text(json.dumps({'status':p['test_status'],'run_id':p['run_id'],'plan_sha256':hashlib.sha256((b/'PLAN.json').read_bytes()).hexdigest()}));(r/'TERMINAL').write_text('done')\n")
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        arms = []
        for i in range(2):
            bundle = tmp_path / f'bundle{i}'
            bundle.mkdir()
            output = tmp_path / f'run{i}'
            (bundle / 'PLAN.json').write_text(json.dumps({'run_id': f'run{i}', 'output': str(output), 'test_status': first_status if i == 0 else 'natural_complete'}))
            (bundle / 'SHA256SUMS').write_text(sha(bundle / 'PLAN.json') + '  PLAN.json\n')
            arms.append({'run_id': f'run{i}', 'bundle': str(bundle), 'output': str(output), 'plan_sha256': sha(bundle / 'PLAN.json'), 'manifest_sha256': sha(bundle / 'SHA256SUMS')})
        plan = {'supervisor': str(supervisor), 'supervisor_sha256': sha(supervisor), 'python': sys.executable, 'arms': arms, 'budget_seconds': 1, 'drain_seconds': 0, 'global_budget_seconds': 10}
        (tmp_path / 'PLAN.json').write_text(json.dumps(plan))
        result = subprocess.run([sys.executable, str(SCRIPT), '--plan', str(tmp_path / 'PLAN.json'), '--run'], capture_output=True, text=True, timeout=15)
        assert result.returncode == 0, result.stderr
        terminal = json.loads((tmp_path / 'QUEUE_TERMINAL.json').read_text())
        assert len(terminal['results']) == expected_count
        assert terminal['resumed_controller_pid'] == child.pid
        assert 'T' not in (proc / 'status').read_text().split('State:')[1].splitlines()[0]
        assert not list(tmp_path.rglob('COMPLETED'))
        assert (tmp_path / 'run1').exists() == (expected_count == 2)
    finally:
        os.kill(child.pid, signal.SIGCONT)
        child.terminate()
        child.wait(timeout=5)
