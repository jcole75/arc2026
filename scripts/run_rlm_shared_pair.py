"""Shared-server lifecycle for a frozen two-arm RLM scheduling experiment."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def validate_shared_plan(plan):
    capacity = plan.get('shared_task_slots')
    if capacity is None:
        return False
    if type(capacity) is not int or capacity != 15:
        raise ValueError('Initial shared-server experiment requires exactly 15 global task slots')
    arms = plan.get('arms', [])
    if len(arms) != 2 or len({arm['name'] for arm in arms}) != 2:
        raise ValueError('Shared pair requires two separately named arms')
    ports = plan.get('shared_capture_ports', {})
    if set(ports) != {arm['name'] for arm in arms}:
        raise ValueError('Each shared arm requires its own capture port')
    values = list(ports.values()) + [plan['model_port']]
    if len(set(values)) != 3 or any(type(p) is not int or not 1024 <= p <= 65535 for p in values):
        raise ValueError('Shared capture and model ports must be distinct valid ports')
    if plan.get('early_source_capture'):
        raise ValueError('Shared early-source consumers need a separate lifecycle validation')
    if plan.get('concurrency') != 15:
        raise ValueError('Shared pair preserves per-arm concurrency15 with global15 admission')
    return True


def generation_command(plan, arm, folder, bundle, fingerprint):
    from run_rlm_vision_pair import arm_policy_arguments
    run = [plan['python'], '-u', str(bundle / 'scripts/run_nvarc_opencode_fallback.py'),
        '--single-code-only', '--airv-mode', 'single', '--prompt-only-test-inputs',
        '--disable-runtime-recovery', '--disable-direct-candidates', '--rlm-training-context',
        '--no-task-timeout', '--deadline-seconds', '0', '--final-buffer-seconds', '0',
        '--context-size', str(plan['root_context_size']), '--output-limit', str(plan['root_output_limit']),
        '--opencode-variant', 'xhigh', '--stop-on-training-pass', '--detailed-training-feedback',
        '--concurrency', str(plan['concurrency']),
        '--challenges', str(bundle / 'challenges.json'),
        '--nvarc-submission', str(bundle / 'empty_baseline.json'),
        '--output', str(folder / 'pilot/submission.json'),
        '--records-output', str(folder / 'pilot/records.json'),
        '--scratch-root', str(folder / 'pilot/scratch'),
        '--base-url', f"http://127.0.0.1:{plan['shared_capture_ports'][arm['name']]}",
        '--model-id', plan['model_id'], '--opencode-bin', plan['opencode'],
        '--bwrap-bin', '/usr/bin/bwrap', '--opencode-sandbox', '--sandbox-network-mode', 'isolated',
        '--shared-slot-pool', str(Path(plan['remote_output']) / 'shared_slots'),
        '--shared-slot-capacity', str(plan['shared_task_slots']),
        '--shared-slot-server-fingerprint', fingerprint,
        '--shared-slot-run-id', plan['experiment'], '--shared-slot-arm', arm['name']]
    if arm.get('vision'):
        run.extend(['--rlm-vision', '--rlm-vision-cell-size', '32'])
    return run + arm_policy_arguments(arm)


def _stop_owned(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()  # Generator's handler kills its registered native groups.
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        # Failure cleanup only, never a normal solver deadline.
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': int(pid), 'ppid': int(fields[1]), 'start_ticks': int(fields[19])}
    except (OSError, ValueError, IndexError):
        return None


def _track_descendants(parent_pid, tracked):
    table = {int(p.name): identity for p in Path('/proc').iterdir()
             if p.name.isdigit() and (identity := _process_identity(int(p.name))) is not None}
    owned = {parent_pid}
    while True:
        new = {pid for pid, identity in table.items() if identity['ppid'] in owned} - owned
        if not new:
            break
        owned.update(new)
    for pid in owned - {parent_pid}:
        tracked[pid] = table[pid]['start_ticks']


def _kill_tracked(tracked):
    # pidfd binds the signal to the inspected process even if its numeric PID
    # is later reused. Track descendants while their parent is alive so an
    # abnormal generator exit cannot hide native grandchildren by reparenting.
    for pid, start_ticks in tracked.items():
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            current = _process_identity(pid)
            if current and current['start_ticks'] == start_ticks:
                signal.pidfd_send_signal(fd, signal.SIGKILL)
        except ProcessLookupError:
            pass
        finally:
            os.close(fd)


def drain_capture(folder, proxy, *, budget=30):
    """Observe transport receipt flush after generation, not a solver timeout."""
    from run_rlm_vision_pair import write_json
    deadline = time.monotonic() + budget
    while True:
        directories = [p for p in (folder/'http_capture').glob('*') if p.is_dir()]
        pending = [p.name for p in directories if not (p/'result.json').is_file()]
        if not pending or proxy.poll() is not None or time.monotonic() >= deadline:
            write_json(folder/'CAPTURE_DRAIN.json', {'observed_unix': time.time(),
                'request_directories': len(directories), 'pending_receipts': pending,
                'drained': not pending, 'transport_flush_budget_seconds': budget})
            return
        time.sleep(0.2)


def run_shared_pair(plan, root, bundle):
    from run_rlm_vision_pair import write_json, wait_for_model, vision_preflight
    from opencode_shared_slots import SharedSlotPool
    validate_shared_plan(plan)
    states = []
    started = time.time()
    owned_container_id = None
    failure = None
    old_sigterm = signal.getsignal(signal.SIGTERM)

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        # Bind cleanup to the exact container created by the parent, never a
        # potentially reused friendly name.
        expected_id = (root/'container_id.txt').read_text().strip()
        prestart = json.loads(subprocess.check_output(
            ['sudo', 'docker', 'inspect', expected_id], text=True))[0]
        if prestart['Id'] != expected_id or prestart['State'].get('Running'):
            raise RuntimeError('Shared container creation identity is not an idle owned container')
        owned_container_id = expected_id
        docker_start_invoked = time.time()
        subprocess.run(['sudo', 'docker', 'start', owned_container_id], check=True,
                       stdout=(root / 'server_start.txt').open('w'))
        base = f"http://127.0.0.1:{plan['model_port']}"
        wait_for_model(base, owned_container_id, root, started)
        ready = time.time()
        inspected = json.loads(subprocess.check_output(
            ['sudo', 'docker', 'inspect', owned_container_id], text=True))[0]
        if inspected['Id'] != owned_container_id:
            raise RuntimeError('Shared server post-start identity differs from owned container')
        identity = {'container_id': inspected['Id'], 'image': inspected['Image'],
                    'command': inspected['Config']['Cmd'], 'mounts': inspected['Mounts'],
                    'started_at': inspected['State']['StartedAt'], 'model_id': plan['model_id']}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        write_json(root / 'SHARED_SERVER.json', {**identity, 'fingerprint': fingerprint,
                   'server_started_unix': started, 'server_ready_unix': ready,
                   'controller_started_unix': started, 'docker_start_invoked_unix': docker_start_invoked,
                   'shared_task_slots': plan['shared_task_slots']})
        SharedSlotPool(root / 'shared_slots', pool_id=fingerprint,
                       capacity=plan['shared_task_slots'], model_identity=plan['model_id'],
                       server_fingerprint=fingerprint)
        # Both synthetic preflights precede either arm's ARC generation.
        for arm in plan['arms']:
            folder = root / arm['name']
            folder.mkdir(exist_ok=False)
            write_json(folder / 'SHARED_SERVER_REFERENCE.json', {'path': str(root / 'SHARED_SERVER.json'),
                       'fingerprint': fingerprint, 'cold_start_charged_once_at_pair_level': True})
            vision_preflight(base, plan['model_id'], folder)
            states.append({'arm': arm, 'folder': folder, 'generation': None,
                           'proxy': None, 'exit': None, 'descendants': {}})
        for state in states:
            arm, folder = state['arm'], state['folder']
            port = plan['shared_capture_ports'][arm['name']]
            proxy = [plan['python'], '-u', str(bundle / 'scripts/capture_openai_http_traffic.py'),
                     '--listen-host', '127.0.0.1', '--listen-port', str(port),
                     '--upstream-host', '127.0.0.1', '--upstream-port', str(plan['model_port']),
                     '--capture-root', str(folder / 'http_capture')]
            state['proxy'] = subprocess.Popen(proxy, start_new_session=True,
                stdout=(folder / 'proxy.log').open('w'), stderr=subprocess.STDOUT)
            while 'capture_proxy_ready' not in (folder / 'proxy.log').read_text():
                if state['proxy'].poll() is not None:
                    raise RuntimeError('Shared arm capture proxy failed before generation')
                time.sleep(0.2)
        # Prepare every proxy before either generator is launched.
        for state in states:
            arm, folder = state['arm'], state['folder']
            run = generation_command(plan, arm, folder, bundle, fingerprint)
            env = {**os.environ, 'ARC_OPENCODE_SAMPLING_SEED': str(plan['seed']),
                   'PATH': str(Path(plan['python']).parent) + ':' + os.environ.get('PATH', '')}
            write_json(folder / 'command.json', run)
            dispatch = time.time()
            (folder / 'STARTED').write_text(str(dispatch))
            (folder / 'GLOBAL_STARTED_UNIX').write_text(str(started))
            (folder / 'READY').write_text(str(ready))
            state['generation'] = subprocess.Popen(run, env=env, start_new_session=True,
                stdout=(folder / 'pilot.log').open('w'), stderr=subprocess.STDOUT)
            state['dispatch'] = dispatch
            write_json(folder / 'DISPATCH_RECEIPT.json', {'run_id': plan['experiment'],
                'arm': arm['name'], 'pid': state['generation'].pid, 'dispatch_unix': dispatch,
                'challenge_sha256': plan['challenge_sha256'], 'server_fingerprint': fingerprint,
                'global_task_slots': plan['shared_task_slots'], 'per_arm_concurrency': plan['concurrency']})
        last_server_poll = 0.0
        while any(state['exit'] is None for state in states):
            if time.monotonic() - last_server_poll > 10:
                last_server_poll = time.monotonic()
                try:
                    health = json.loads(subprocess.check_output(
                        ['sudo', 'docker', 'inspect', owned_container_id], text=True, timeout=10))[0]
                except (OSError, subprocess.SubprocessError, ValueError) as exc:
                    write_json(root / 'SERVER_OBSERVATION_ERROR.json',
                               {'observed_unix': time.time(), 'error': str(exc)})
                else:
                    if health['Id'] != identity['container_id'] or health['State']['StartedAt'] != identity['started_at']:
                        raise RuntimeError('Shared server identity changed during generation')
                    if health['State'].get('Status') in ('exited', 'dead'):
                        raise RuntimeError('Shared model server terminated during generation')
            for state in states:
                if state['exit'] is not None:
                    continue
                generation, folder = state['generation'], state['folder']
                _track_descendants(generation.pid, state['descendants'])
                if state['proxy'].poll() is not None and generation.poll() is None:
                    raise RuntimeError('Shared capture proxy failed during generation')
                code = generation.poll()
                if code is None:
                    continue
                state['exit'] = code
                finished = time.time()
                for name in ('GENERATION_TERMINAL', 'GENERATION_FROZEN', 'TERMINAL'):
                    (folder / name).write_text(str(finished))
                (folder / 'GENERATION_EXIT_CODE').write_text(str(code))
                if code == 0:
                    (folder / 'COMPLETED').write_text(str(finished))
                write_json(folder / 'CLOCK.json', {'generation_exit_code': code,
                    'arm_dispatch_unix': state['dispatch'], 'finished_unix': finished,
                    'arm_elapsed_seconds': finished - state['dispatch'],
                    'startup_inclusive_elapsed_seconds': finished - started,
                    'shared_startup': True, 'cold_start_charged_once_at_pair_level': True,
                    'root_task_deadline': None, 'budget_seconds': None})
                drain_capture(folder, state['proxy'])
                _stop_owned(state['proxy'])
                if code != 0:
                    # A killed generator may leave native grandchildren. End
                    # this shared server before releasing it to another run.
                    raise RuntimeError(f"Shared arm {state['arm']['name']} exited {code}")
            time.sleep(1)
        write_json(root / 'SHARED_PAIR_CLOCK.json', {'started_unix': started, 'ready_unix': ready,
                   'finished_unix': time.time(), 'startup_seconds': ready - started,
                   'pair_elapsed_seconds': time.time() - started,
                   'arm_exit_codes': {s['arm']['name']: s['exit'] for s in states}})
        if any(state['exit'] != 0 for state in states):
            raise RuntimeError('A shared arm failed; preserve peer results without promotion')
    except BaseException as exc:
        failure = f'{type(exc).__name__}: {exc}'
        write_json(root/'FAILED', {'observed_unix': time.time(), 'error': failure})
        raise
    finally:
        cleanup_errors = []
        for state in states:
            for action in (lambda: _stop_owned(state['generation']),
                           lambda: _kill_tracked(state['descendants'])):
                try:
                    action()
                except Exception as exc:
                    cleanup_errors.append(f"{state['arm']['name']}: {exc}")
            try:
                if state['generation'] is not None and state['exit'] is None:
                    folder = state['folder']
                    write_json(folder/'ABORTED.json', {'observed_unix': time.time(),
                        'reason': failure or 'shared parent cleanup', 'generation_exit_code': state['generation'].poll()})
                    (folder/'GENERATION_EXIT_CODE').write_text(str(state['generation'].poll()))
                    (folder/'GENERATION_TERMINAL').write_text(str(time.time()))
                    (folder/'TERMINAL').write_text(str(time.time()))
                    drain_capture(folder, state['proxy'])
            except Exception as exc:
                cleanup_errors.append(f"{state['arm']['name']} receipt: {exc}")
            try:
                _stop_owned(state['proxy'])
            except Exception as exc:
                cleanup_errors.append(f"{state['arm']['name']} proxy: {exc}")
        if owned_container_id is not None:
            try:
                with (root / 'server.log').open('w') as log:
                    subprocess.run(['sudo', 'docker', 'logs', owned_container_id], stdout=log,
                                   stderr=subprocess.STDOUT)
                subprocess.run(['sudo', 'docker', 'stop', '--time', '30', owned_container_id], check=True,
                               stdout=(root / 'server_stop.txt').open('w'))
            except Exception as exc:
                cleanup_errors.append(f'owned server cleanup: {exc}')
        signal.signal(signal.SIGTERM, old_sigterm)
        if cleanup_errors:
            write_json(root/'CLEANUP_ERRORS.json', {'errors': cleanup_errors})
            write_json(root/'FAILED', {'observed_unix': time.time(), 'error': failure,
                                      'cleanup_errors': cleanup_errors})
            if failure is None:
                raise RuntimeError('Shared pair cleanup failed; inspect before continuation')
