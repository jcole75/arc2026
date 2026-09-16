"""Run two bounded pilots before resuming one parked, unchanged controller.

The plan and pause receipt are root-owned deployment artifacts. This utility
never writes solver success markers and never stops a model server directly.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def write(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = args.plan.parent
    assert digest(plan['supervisor']) == plan['supervisor_sha256']
    for arm in plan['arms']:
        bundle = Path(arm['bundle'])
        assert digest(bundle / 'PLAN.json') == arm['plan_sha256']
        assert digest(bundle / 'SHA256SUMS') == arm['manifest_sha256']
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
        assert not (Path(arm['output']) / 'STARTED').exists()
    if not args.run:
        print(json.dumps({'status': 'validated', 'mutated': False}))
        return
    with (root / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (root / 'QUEUE_TERMINAL.json').exists()
        paused = json.loads((root / 'PAUSED_CONTROLLER.json').read_text())
        pid = int(paused['pid'])
        process = Path('/proc') / str(pid)
        def validate_parked():
            assert process.joinpath('cmdline').read_bytes().rstrip(b'\0').split(b'\0') == [x.encode() for x in paused['argv']]
            assert process.joinpath('stat').read_text().split(') ', 1)[1].split()[19] == paused['start_ticks']
            assert 'T' in process.joinpath('status').read_text().split('State:', 1)[1].splitlines()[0]
        validate_parked()
        completed = []
        try:
            for arm in plan['arms']:
                write(root / 'QUEUE_STATUS.json', {'status': 'running_or_waiting_predecessor', 'arm': arm['run_id'], 'pid': os.getpid(), 'observed_unix': time.time()})
                command = [plan['python'], '-u', plan['supervisor'], '--bundle', arm['bundle'], '--budget-seconds', str(plan['budget_seconds']), '--drain-seconds', str(plan['drain_seconds']), '--global-budget-seconds', str(plan['global_budget_seconds']), '--run']
                with (root / (arm['run_id'] + '.log')).open('a') as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                result_path = Path(arm['output']) / 'BUDGET_RESULT.json'
                receipt = json.loads(result_path.read_text()) if result_path.exists() else {}
                identity_valid = (
                    receipt.get('run_id') == arm['run_id']
                    and receipt.get('plan_sha256') == arm['plan_sha256']
                    and (Path(arm['output']) / 'TERMINAL').is_file()
                )
                completed.append({'run_id': arm['run_id'], 'exit_code': result.returncode, 'result': receipt, 'identity_valid': identity_valid})
                if not identity_valid or receipt.get('status') not in {'natural_complete', 'budget_censored'}:
                    break
        finally:
            validate_parked()
            descriptor = os.pidfd_open(pid)
            try:
                validate_parked()
                signal.pidfd_send_signal(descriptor, signal.SIGCONT)
            finally:
                os.close(descriptor)
            write(root / 'QUEUE_TERMINAL.json', {'observed_unix': time.time(), 'results': completed, 'resumed_controller_pid': pid, 'solver_success_markers_fabricated': False})
            write(root / 'QUEUE_STATUS.json', {'status': 'terminal', 'observed_unix': time.time(), 'resumed_controller_pid': pid})


if __name__ == '__main__':
    main()
