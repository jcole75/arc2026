#!/usr/bin/env python3
"""Bounded, host-scored ARC2 baseline using an already-owned model server."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time
import urllib.request

from rlvr_core import DATA, PYTHON, digest, read_json, write_json, validate_development
from rlvr_harness_contract import HARNESS_MODEL_ID
from rlvr_integrity import audit_capture_tools, completed_coverage
from run_rlvr_harness_continuation_20260920 import environment, episode_command, stop_owned
from run_rlvr_matched_dev32_20260922 import score_submission, set_arg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--seconds', type=int, default=1200)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--panel-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=2026092303)
    args = parser.parse_args()
    if args.seconds <= 0 or args.concurrency <= 0 or args.panel_size <= 0:
        parser.error('seconds, concurrency and panel-size must be positive')
    args.output.mkdir(exist_ok=False)
    manifest, panel_all, gold_all = validate_development(DATA)
    panel_all = dict(sorted(panel_all.items(), key=lambda item: (-len(item[1]['test']), item[0])))
    panel = dict(list(panel_all.items())[:args.panel_size])
    gold_all = read_json(DATA/'grader/development_solutions.json')
    gold = {task_id: gold_all[task_id] for task_id in panel}
    write_json(args.output/'challenges.json', panel)
    write_json(args.output/'empty.json', {})
    with urllib.request.urlopen('http://127.0.0.1:18081/v1/models', timeout=5) as reply:
        models = json.loads(reply.read())
    if args.model_id not in [entry['id'] for entry in models['data']]:
        raise ValueError('unexpected model server identity')
    plan = {
        'source': manifest.get('development_title', 'Mixed sanity dev32') + ' subset, multiple-test tasks first',
        'dataset_path': str(DATA), 'evaluation_is_holdout30': bool(manifest.get('development_is_reserved_holdout')), 'panel_composition': manifest['splits']['development'],
        'source_by_task': {k:manifest.get('source_by_task',{}).get(k,'unknown') for k in panel},
        'task_ids': list(panel), 'query_count': sum(len(task['test']) for task in panel.values()),
        'model_id': args.model_id, 'server_model_identity_verified': True,
        'dataset_sha256': digest(DATA/'MANIFEST.json'),
        'challenges_sha256': digest(args.output/'challenges.json'),
        'concurrency': args.concurrency, 'seconds': args.seconds, 'seed': args.seed,
        'client_model_alias': HARNESS_MODEL_ID,
        'note': ('OpenCode and the server use the same candidate model ID.'
                 if HARNESS_MODEL_ID == args.model_id else
                 'OpenCode uses an alias routed to the verified candidate model; this is feasibility evidence, not a model-native prompt comparison.'),
        'holdout30_excluded_from_rl': True, 'query_labels_host_only': True,
    }
    write_json(args.output/'PLAN.json', plan)
    source, rlvr = args.bundle/'harness', args.bundle/'rlvr'
    env = environment(source, args.seed)
    proxy = runner = None
    started = time.time()
    try:
        cmd = [str(PYTHON), str(rlvr/'capture_openai_http_traffic.py'),
            '--listen-host', '127.0.0.1', '--listen-port', '18420',
            '--upstream-host', '127.0.0.1', '--upstream-port', '18081',
            '--capture-root', str(args.output/'capture'), '--include-usage',
            '--client-model-id', HARNESS_MODEL_ID, '--upstream-model-id', args.model_id]
        with (args.output/'proxy.log').open('w') as log:
            proxy = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        for _ in range(30):
            if proxy.poll() is not None:
                raise RuntimeError('model-routing proxy exited during startup')
            try:
                with urllib.request.urlopen('http://127.0.0.1:18420/v1/models', timeout=2) as reply:
                    reply.read()
                break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError('model-routing proxy did not become ready')
        cmd = episode_command(args.output, '', source, 18420, args.seconds)
        cmd[2] = str(rlvr/'rlvr_harness_native_entry.py')
        cmd.remove('--no-task-timeout')
        for key, value in [('--concurrency', args.concurrency), ('--deadline-seconds', args.seconds),
                           ('--final-buffer-seconds', 60), ('--challenges', args.output/'challenges.json'),
                           ('--nvarc-submission', args.output/'empty.json')]:
            set_arg(cmd, key, value)
        write_json(args.output/'COMMAND.json', cmd)
        with (args.output/'runner.log').open('w') as log:
            runner = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        while runner.poll() is None:
            submission = read_json(args.output/'submission.json') if (args.output/'submission.json').exists() else {}
            score = score_submission(panel, gold, submission)
            records = read_json(args.output/'records.json').get('records', []) if (args.output/'records.json').exists() else []
            score.update(completed_coverage(panel, records))
            write_json(args.output/'TOOL_INTEGRITY.json', audit_capture_tools(args.output/'capture'))
            write_json(args.output/'SCORE.json', score)
            write_json(args.output/'STATUS.json', {'phase': 'evaluating', 'elapsed_seconds': time.time()-started,
                                                   'score': score})
            if time.time()-started > args.seconds+300:
                raise TimeoutError('baseline exceeded finalization allowance')
            time.sleep(15)
        if runner.returncode:
            raise RuntimeError(f'candidate baseline runner exited {runner.returncode}')
        runner = None
        score = score_submission(panel, gold, read_json(args.output/'submission.json'))
        score.update(completed_coverage(panel, read_json(args.output/'records.json')['records']))
        write_json(args.output/'TOOL_INTEGRITY.json', audit_capture_tools(args.output/'capture'))
        score['charged_seconds_excluding_server_startup'] = time.time()-started
        score['correct_outputs_per_hour_warm'] = score['correct_top2']*3600/score['charged_seconds_excluding_server_startup']
        write_json(args.output/'SCORE.json', score)
        write_json(args.output/'RESULT.json', {'status': 'complete', 'plan': plan, 'score': score})
        write_json(args.output/'STATUS.json', {'phase': 'completed', 'observed_unix': time.time()})
    except BaseException as error:
        write_json(args.output/'STATUS.json', {'phase': 'failed', 'error': repr(error), 'observed_unix': time.time()})
        raise
    finally:
        stop_owned(runner)
        stop_owned(proxy)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
