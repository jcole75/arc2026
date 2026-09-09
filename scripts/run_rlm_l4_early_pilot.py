#!/usr/bin/env python3
"""Run one frozen L4 RLM pilot with independent early-answer publication.

The model server is owned by the L4 scheduler. This controller never starts,
stops or reconfigures it. No solutions or score paths are accepted here.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def verify_bundle(bundle):
    entries = (bundle / 'SHA256SUMS').read_text().splitlines()
    if not entries:
        raise ValueError('empty frozen bundle manifest')
    names = set()
    for line in entries:
        digest, name = line.split(maxsplit=1)
        names.add(name.lstrip('*'))
        path = bundle / name.lstrip('*')
        if not path.resolve().is_relative_to(bundle) or path.is_symlink():
            raise ValueError('unsafe bundle manifest path')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'frozen bundle hash mismatch: {name}')
    if not {'PLAN.json', 'challenges.json', 'empty_baseline.json',
            'scripts/run_nvarc_opencode_fallback.py',
            'scripts/eval_opencode_precommit_reconcile_arc2.py',
            'scripts/opencode_early_snapshot_queue.py',
            'scripts/opencode_early_answer_consumer.py',
            'scripts/opencode_early_answer_worker.py',
            'scripts/opencode_early_candidate_selection.py',
            'scripts/opencode_early_submission.py',
            'scripts/capture_openai_http_traffic.py',
            'scripts/arc_training_repl.py', 'scripts/arc_rlm_support.py',
            'src/modules/opencode_arc_runner.py',
            'src/modules/landlock_rlm_relay_20260908.py',
            'scripts/run_rlm_l4_early_pilot.py'}.issubset(names):
        raise ValueError('required controller/generation inputs are not bound')


def commands(bundle, plan, root, started):
    """Build explicit argv; no shell expansion, query labels or deadline changes."""
    runtime = plan['runtime']
    python = runtime['python']
    capture_port = runtime['capture_port']
    proxy = [python, '-u', str(bundle / 'scripts/capture_openai_http_traffic.py'),
             '--listen-host', '127.0.0.1', '--listen-port', str(capture_port),
             '--upstream-host', '127.0.0.1', '--upstream-port', str(runtime['model_port']),
             '--capture-root', str(root / 'http_capture')]
    generation = [python, '-u', str(bundle / 'scripts/run_nvarc_opencode_fallback.py'),
                  *plan['fixed_solver_arguments'],
                  '--challenges', str(bundle / 'challenges.json'),
                  '--nvarc-submission', str(bundle / 'empty_baseline.json'),
                  '--output', str(root / 'pilot/submission.json'),
                  '--records-output', str(root / 'pilot/records.json'),
                  '--scratch-root', str(root / 'pilot/scratch'),
                  '--base-url', f'http://127.0.0.1:{capture_port}',
                  '--model-id', runtime['model_id'], '--opencode-bin', runtime['opencode'],
                  '--early-source-queue', str(root / 'early_queue'),
                  '--early-source-run-id', plan['run_id'],
                  '--early-source-provenance', str(bundle / 'PLAN.json')]
    consumer = [python, '-u', str(bundle / 'scripts/opencode_early_answer_consumer.py'),
                '--queue-root', str(root / 'early_queue'),
                '--output-root', str(root / 'early_worker'),
                '--solver-workspace', str(root / 'pilot/scratch'),
                '--watch', '--terminal-marker', str(root / 'GENERATION_TERMINAL'),
                '--poll-seconds', '1', '--max-workers', '2',
                '--worker-sandbox-backend', 'landlock',
                '--checkpoint-root', str(root / 'early_checkpoints'),
                '--challenges', str(bundle / 'challenges.json'),
                '--run-id', plan['run_id'], '--run-started-unix', str(started)]
    return {'proxy': proxy, 'consumer': consumer, 'generation': generation}


def observed_server_times(clock, runtime, now):
    field = runtime.get('server_launch_field', 'launch_started_unix')
    if field not in ('launch_started_unix', 'launch_requested_unix'):
        raise ValueError('unrecognized server launch clock field')
    started = float(clock[field])
    ready = float(clock['server_ready_unix'])
    if not 0 < started <= ready <= now:
        raise ValueError('invalid observed startup clock')
    return started, ready


def validate_plan(plan):
    """Check controller inputs without contacting a server or creating a run.

    Argument-parser validation alone missed a missing top-level seed during a
    real launch. Validate the fields this controller consumes before STARTED is
    written, so a configuration error cannot turn a fresh run into a used root.
    Remote paths are checked for shape, not existence on the staging machine.
    """
    if not isinstance(plan, dict):
        raise ValueError('plan must be an object')
    if plan.get('status') != 'frozen_ready_to_dispatch':
        raise ValueError('pilot plan has not passed launch review')
    if not isinstance(plan.get('run_id'), str) or not plan['run_id'].strip():
        raise ValueError('plan.run_id must be a nonempty string')
    if type(plan.get('seed')) is not int:
        raise ValueError('plan.seed must be an explicit integer')
    runtime = plan.get('runtime')
    if not isinstance(runtime, dict):
        raise ValueError('plan.runtime must be an object')
    for name in ('python', 'opencode', 'model_id', 'output_root',
                 'server_clock_path', 'server_clock_sha256'):
        if not isinstance(runtime.get(name), str) or not runtime[name].strip():
            raise ValueError(f'plan.runtime.{name} must be a nonempty string')
    for name in ('output_root', 'server_clock_path'):
        if not Path(runtime[name]).is_absolute():
            raise ValueError(f'plan.runtime.{name} must be an absolute remote path')
    digest = runtime['server_clock_sha256']
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('plan.runtime.server_clock_sha256 must be a bound SHA256')
    for name in ('model_port', 'capture_port'):
        value = runtime.get(name)
        if type(value) is not int or not 1 <= value <= 65535:
            raise ValueError(f'plan.runtime.{name} must be an integer TCP port')
    if runtime['model_port'] == runtime['capture_port']:
        raise ValueError('model and capture ports must differ')
    if runtime.get('server_launch_field', 'launch_started_unix') not in (
            'launch_started_unix', 'launch_requested_unix'):
        raise ValueError('unrecognized server launch clock field')
    arguments = plan.get('fixed_solver_arguments')
    if not isinstance(arguments, list) or not arguments or not all(
            isinstance(value, str) and value for value in arguments):
        raise ValueError('plan.fixed_solver_arguments must be a nonempty string list')


def validate_runtime_inputs(bundle, plan, root):
    """Catch observed setup failures before spending a run's startup clock."""
    # The proxy owns creation of this directory and refuses to reuse it.
    # Preserve any existing capture, including an empty pre-created directory.
    if (root / 'http_capture').exists():
        raise ValueError('capture directory already exists; use a fresh run root')
    arguments = plan['fixed_solver_arguments']
    panel_paths = []
    for index, argument in enumerate(arguments):
        if argument == '--task-panel-manifest':
            if index + 1 == len(arguments):
                raise ValueError('task panel manifest argument has no path')
            panel_paths.append(Path(arguments[index + 1]))
        elif argument.startswith('--task-panel-manifest='):
            panel_paths.append(Path(argument.split('=', 1)[1]))
    for path in panel_paths:
        if not path.is_absolute():
            path = bundle / path
        # Inspect the actual dispatched path, so a doubled retry suffix fails
        # before the model sees a request. verify_bundle already checked hashes.
        if not path.is_file():
            raise ValueError(f'task panel manifest does not exist: {path}')
        names = {line.split(maxsplit=1)[1].lstrip('*')
                 for line in (bundle / 'SHA256SUMS').read_text().splitlines()}
        bound = {str((bundle / name).resolve()) for name in names}
        if str(path.resolve()) not in bound:
            raise ValueError('task panel manifest is not bound in frozen bundle')


def main():  # noqa: PLR0912
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--validate-only', action='store_true',
                        help='Verify frozen inputs and plan without run writes or server access.')
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    verify_bundle(bundle)
    plan = json.loads((bundle / 'PLAN.json').read_text())
    validate_plan(plan)
    if args.validate_only:
        print(json.dumps({'status': 'validated_not_dispatched', 'run_id': plan['run_id']}))
        return
    runtime = plan['runtime']
    root = Path(runtime['output_root']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / 'STARTED').exists():
        raise ValueError('never restart an existing run in place')
    validate_runtime_inputs(bundle, plan, root)
    for relative in ('early_queue', 'pilot/scratch'):
        (root / relative).mkdir(parents=True, exist_ok=True)
    # Clock source was observed by the server scheduler, not inferred from a
    # directory mtime or invented by this later controller.
    clock_path = Path(runtime['server_clock_path'])
    clock_bytes = clock_path.read_bytes()
    if hashlib.sha256(clock_bytes).hexdigest() != runtime['server_clock_sha256']:
        raise ValueError('server clock binding changed')
    clock = json.loads(clock_bytes)
    started, ready = observed_server_times(clock, runtime, time.time())
    with urllib.request.urlopen(f"http://127.0.0.1:{runtime['model_port']}/health", timeout=5):
        pass
    argv = commands(bundle, plan, root, started)
    write_json(root / 'COMMANDS.json', argv)
    (root / 'STARTED').write_text(str(time.time()))
    (root / 'GLOBAL_STARTED_UNIX').write_text(str(started))
    environment = {**os.environ, 'PYTHONPATH': str(bundle),
                   'ARC_OPENCODE_SAMPLING_SEED': str(plan['seed'])}
    logs, processes = {}, {}
    try:
        for name in ('proxy', 'consumer', 'generation'):
            logs[name] = (root / f'{name}.log').open('w')
            processes[name] = subprocess.Popen(argv[name], cwd=bundle, env=environment,
                stdout=logs[name], stderr=subprocess.STDOUT)
            if name == 'proxy':
                # Readiness observation has no fixed compilation/task cutoff.
                while 'capture_proxy_ready' not in (root / 'proxy.log').read_text():
                    if processes[name].poll() is not None:
                        raise RuntimeError('capture proxy terminated before readiness')
                    time.sleep(.2)
            elif name == 'consumer':
                while not any((root / 'early_checkpoints/snapshots').glob('*/COMPLETE.json')):
                    if processes[name].poll() is not None:
                        raise RuntimeError('consumer terminated before initial checkpoint readiness')
                    time.sleep(.2)
        generation_started = time.time()
        write_json(root / 'DISPATCH.json', {'run_id': plan['run_id'],
            'controller_pid': os.getpid(), 'pids': {k: v.pid for k, v in processes.items()},
            'server_launch_unix': started, 'server_ready_unix': ready,
            'server_launch_clock_field': runtime.get('server_launch_field', 'launch_started_unix'),
            'generation_dispatched_unix': generation_started,
            'startup_seconds': ready - started, 'preflight_setup_seconds': generation_started - ready})
        while processes['generation'].poll() is None:
            write_json(root / 'CONTROLLER_STATUS.json', {'status': 'running',
                'observed_unix': time.time(), 'startup_inclusive_seconds': time.time() - started,
                'pids': {k: v.pid for k, v in processes.items()},
                'exit_codes': {k: v.poll() for k, v in processes.items()},
                'note': 'A failed observer is visible here; it never silently changes the solver policy.'})
            time.sleep(2)
        generation_exit = processes['generation'].returncode
        (root / 'GENERATION_EXIT_CODE').write_text(str(generation_exit))
        (root / 'GENERATION_TERMINAL').write_text(str(time.time()))
        processes['consumer'].wait()  # Drain finite CPU work; no solver cutoff.
        consumer_exit = processes['consumer'].returncode
        proxy_exit = processes['proxy'].poll()
        status = 'complete' if generation_exit == consumer_exit == 0 and proxy_exit is None else 'failed'
        write_json(root / 'FINAL_STATUS.json', {'status': status, 'run_id': plan['run_id'],
            'generation_exit_code': generation_exit, 'consumer_exit_code': consumer_exit,
            'capture_proxy_exit_before_cleanup': proxy_exit,
            'startup_inclusive_seconds': time.time() - started,
            'query_solutions_loaded': False, 'scoring_performed': False})
        (root / 'TERMINAL').write_text(str(time.time()))
        if status != 'complete':
            raise RuntimeError('pilot component failed; inspect immutable records before another run')
        (root / 'COMPLETED').write_text(str(time.time()))
    finally:
        # A controller setup failure must not leave auxiliary processes behind.
        # Never terminate an already dispatched generation or its model server.
        generation = processes.get('generation')
        if generation is None or generation.poll() is not None:
            for name in ('consumer', 'proxy'):
                process = processes.get(name)
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        for handle in logs.values():
            handle.close()


if __name__ == '__main__':
    main()
