#!/usr/bin/env python3
"""Fresh, sequential base/LoRA Qwen3.5 evaluation on the frozen ARC2 dev32."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from rlvr_core import DATA, MODEL, PYTHON, SETUP, digest, read_json, write_json, validate_development
from rlvr_harness_contract import BASE_MODEL_ID, HARNESS_MODEL_ID
from rlvr_integrity import audit_capture_tools, completed_coverage
from run_rlvr_harness_continuation_20260920 import (
    environment, episode_command, gpu_idle, start_server, stop_owned, wait_ready,
)
from run_rlvr_matched_dev32_20260922 import score_submission, set_arg


def verified_panel():
    manifest, panel, gold = validate_development(DATA)
    panel = dict(sorted(panel.items(), key=lambda item: (-len(item[1]['test']), item[0])))
    return manifest, panel, gold


def wait_gpu_idle(timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if gpu_idle():
            return
        time.sleep(2)
    raise TimeoutError('owned server did not release the GPU')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--adapter', required=True, type=Path)
    parser.add_argument('--seconds', type=int, default=3600)
    parser.add_argument('--seed', type=int, default=2026092305)
    parser.add_argument('--arm-order', choices=('base-first', 'trained-first'), default='base-first')
    args = parser.parse_args()
    if args.seconds <= 0 or HARNESS_MODEL_ID != 'qwen35-9b' or BASE_MODEL_ID != 'qwen35-9b-base':
        raise ValueError('positive deadline and model-native Qwen3.5 identities required')
    if not os.environ.get('ARC2_RLVR_MODEL_PATH') or not os.environ.get('ARC2_RLVR_TOKENIZER_PATH'):
        raise ValueError('explicit model and tokenizer paths required')
    update = read_json(args.adapter.parent / 'RESULT.json')
    if (update.get('status') != 'PASS' or update.get('optimizer_updates') != 1
            or not update.get('full_gradient_coverage')
            or not update.get('changed_adapter_tensors')):
        raise ValueError('trained adapter lacks a verified full-gradient optimizer update')
    if digest(args.adapter / 'adapter_model.safetensors') != update.get('adapter_sha256'):
        raise ValueError('trained adapter does not match its update receipt')
    manifest, panel, gold = verified_panel()
    source, rlvr = args.bundle / 'harness', args.bundle / 'rlvr'
    proxy_help = subprocess.run([str(PYTHON), str(rlvr / 'capture_openai_http_traffic.py'), '--help'],
                                capture_output=True, text=True, check=True).stdout
    if '--client-model-id' not in proxy_help or '--upstream-model-id' not in proxy_help:
        raise ValueError('frozen proxy cannot route matched model identities')
    if not source.is_dir() or not rlvr.is_dir():
        raise ValueError('missing frozen evaluation bundle')
    args.output.mkdir(exist_ok=False)
    write_json(args.output / 'challenges.json', panel)
    write_json(args.output / 'empty.json', {})
    arms = ['base', 'trained'] if args.arm_order == 'base-first' else ['trained', 'base']
    plan = dict(panel=manifest.get('development_title', 'Mixed sanity dev32'), task_order=list(panel),
                dataset_path=str(DATA), evaluation_is_holdout30=bool(manifest.get('development_is_reserved_holdout')), panel_composition=manifest['splits']['development'],
                source_by_task={k:manifest.get('source_by_task',{}).get(k,'unknown') for k in panel},
                outputs=sum(len(t['test']) for t in panel.values()), arms=arms, seed=args.seed, concurrency_per_arm=15,
                arm_budget_seconds=args.seconds, model=str(MODEL), tokenizer=os.environ['ARC2_RLVR_TOKENIZER_PATH'],
                client_model_id=HARNESS_MODEL_ID, base_served_id=BASE_MODEL_ID,
                trained_served_id=HARNESS_MODEL_ID, adapter=str(args.adapter),
                adapter_sha256=update['adapter_sha256'], optimizer_sha256=update.get('optimizer_sha256'),
                dataset_sha256=digest(DATA / 'MANIFEST.json'),
                challenges_sha256=digest(args.output / 'challenges.json'),
                server_restarted_between_arms=True, context_tokens=65536,
                query_labels_host_only=True, holdout30_excluded_from_rl=True,
                promotion_claimed=False)
    write_json(args.output / 'PLAN.json', plan)
    lock = (SETUP / 'gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not gpu_idle():
        raise RuntimeError('GPU occupied; refusing to interfere')
    results = {}
    started = time.time()
    server = proxy = runner = None
    try:
        for arm in arms:
            folder = args.output / arm
            folder.mkdir()
            write_json(args.output / 'STATUS.json', {'phase': 'starting_server', 'arm': arm,
                                                    'observed_unix': time.time()})
            arm_start = time.time()
            server = start_server(folder, args.adapter, source, max_num_seqs=15)
            with urllib.request.urlopen('http://127.0.0.1:18081/v1/models', timeout=5) as response:
                models = json.loads(response.read())
            model_ids = {entry['id'] for entry in models['data']}
            if {BASE_MODEL_ID, HARNESS_MODEL_ID} - model_ids:
                raise RuntimeError('base/LoRA server identities missing')
            write_json(folder / 'MODELS.json', models)
            env = environment(source, args.seed)
            proxy_command = [str(PYTHON), str(rlvr / 'capture_openai_http_traffic.py'),
                             '--listen-host', '127.0.0.1', '--listen-port', '18420',
                             '--upstream-host', '127.0.0.1', '--upstream-port', '18081',
                             '--capture-root', str(folder / 'capture'), '--include-usage',
                             '--client-model-id', HARNESS_MODEL_ID,
                             '--upstream-model-id', BASE_MODEL_ID if arm == 'base' else HARNESS_MODEL_ID]
            write_json(folder / 'PROXY_COMMAND.json', proxy_command)
            with (folder / 'proxy.log').open('w') as log:
                proxy = subprocess.Popen(proxy_command, stdout=log, stderr=subprocess.STDOUT,
                                         env=env, start_new_session=True)
            wait_ready(proxy, 18420, 30)
            command = episode_command(folder, '', source, 18420, args.seconds)
            command[2] = str(rlvr / 'rlvr_harness_native_entry.py')
            command.remove('--no-task-timeout')
            for key, value in [('--concurrency', 15), ('--deadline-seconds', args.seconds),
                               ('--final-buffer-seconds', 60),
                               ('--challenges', args.output / 'challenges.json'),
                               ('--nvarc-submission', args.output / 'empty.json')]:
                set_arg(command, key, value)
            write_json(folder / 'COMMAND.json', command)
            runner_start = time.time()
            with (folder / 'runner.log').open('w') as log:
                runner = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                          env=env, start_new_session=True)
            while runner.poll() is None:
                submission = read_json(folder / 'submission.json') if (folder / 'submission.json').exists() else {}
                score = score_submission(panel, gold, submission)
                records = read_json(folder / 'records.json').get('records', []) if (folder / 'records.json').exists() else []
                coverage = completed_coverage(panel, records)
                write_json(folder / 'TOOL_INTEGRITY.json', audit_capture_tools(folder / 'capture'))
                score.update(coverage)
                write_json(folder / 'SCORE.json', score)
                write_json(args.output / 'STATUS.json', {'phase': 'evaluating', 'arm': arm,
                    **coverage,
                    'elapsed_seconds': time.time() - runner_start,
                    'correct_top2': score['correct_top2'], 'observed_unix': time.time()})
                if time.time() - runner_start > args.seconds + 300:
                    raise TimeoutError('runner exceeded whole-arm finalization allowance')
                time.sleep(15)
            if runner.returncode:
                raise RuntimeError(f'{arm} solver runner exited {runner.returncode}')
            runner = None
            score = score_submission(panel, gold, read_json(folder / 'submission.json'))
            score.update(completed_coverage(panel, read_json(folder / 'records.json')['records']))
            write_json(folder / 'TOOL_INTEGRITY.json', audit_capture_tools(folder / 'capture'))
            score['charged_seconds'] = time.time() - arm_start
            score['warm_seconds'] = time.time() - runner_start
            score['correct_outputs_per_hour'] = score['correct_top2'] * 3600 / score['charged_seconds']
            score['warm_correct_outputs_per_hour'] = score['correct_top2'] * 3600 / score['warm_seconds']
            write_json(folder / 'SCORE.json', score)
            results[arm] = score
            stop_owned(proxy); proxy = None
            stop_owned(server); server = None
            wait_gpu_idle()
        write_json(args.output / 'RESULT.json', {'status': 'complete', 'plan': plan,
            'arms': results, 'total_gpu_wall_seconds': time.time() - started,
            'promotion_claimed': False})
        write_json(args.output / 'STATUS.json', {'phase': 'completed', 'observed_unix': time.time()})
    except BaseException as error:
        write_json(args.output / 'STATUS.json', {'phase': 'failed', 'error': repr(error),
                                                'observed_unix': time.time()})
        raise
    finally:
        stop_owned(runner); stop_owned(proxy); stop_owned(server)
        write_json(args.output / 'TERMINAL.json', {'complete': (args.output / 'RESULT.json').exists(),
                                                   'finished_unix': time.time()})
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
