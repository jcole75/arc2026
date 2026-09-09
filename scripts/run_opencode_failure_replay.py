#!/usr/bin/env python3
"""Compare selected repair/fresh arms on a frozen training-selected cohort.

This diagnostic never executes query inputs or reads query solutions. The three
default arms share a server, so their concurrent wall times are not isolated
throughput.  ``--arms`` permits a preregistered subset or a budget variant
without changing the historical default.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib
import json
from pathlib import Path
import signal
import sys
import time
from urllib.parse import urlparse


ARMS = ('fresh', 'repair_nothink', 'repair_think4k')
ARM_CHOICES = (*ARMS, 'repair_think4k12k')
REPAIR_PROMPT = """The proposed ARC program fails the supplied training examples.
Infer the transformation demonstrated by those examples and correct the program.
Return one complete deterministic Python function def transform(grid) in a Python
code fence. The input and output are rectangular lists of lists of integer colors
0 through 9. Leave the caller's input unchanged. Do not execute or render query
outputs. Use a general rule, without task IDs or memorized example grids.

CURRENT PROGRAM:
{source}

TRAINING-ONLY VERIFIER FEEDBACK:
{feedback}

VISIBLE TASK:
{task}
"""


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def checked_task(task):
    if not task.get('train') or not task.get('test'):
        raise ValueError('empty task')
    if any(set(row) != {'input'} for row in task['test']):
        raise ValueError('query outputs must be absent')
    return {'train': [{'input': p['input'], 'output': p['output']} for p in task['train']],
            'test': [{'input': p['input']} for p in task['test']]}


def repair_prompt(item, protocol):
    return REPAIR_PROMPT.format(
        source=item['source'], feedback=item['feedback'],
        task=protocol.build_pseudocode_user_prompt(checked_task(item['task'])))


def run_job(item, arm, args, protocol, deadline):
    started = time.time()
    root = args.root / arm / item['task_id']
    root.mkdir(parents=True, exist_ok=False)
    task = checked_task(item['task'])
    stages = []
    seed = int(item['seed'])

    def call(name, prompt, thinking, total, call_seed):
        remaining = deadline - time.time() - 10
        if remaining <= 0:
            raise TimeoutError('shared diagnostic deadline reached before request')
        (root / (name + '.prompt.txt')).write_text(prompt)
        stage = protocol._direct_chat_stage(
            name=name, prompt=prompt, args=args, thinking_budget=thinking,
            max_tokens=total, seed=call_seed, enable_thinking=thinking > 0,
            reasoning_effort='xhigh' if thinking else None,
            timeout_s=min(480.0, remaining))
        stages.append(stage)
        write_json(root / (name + '.json'), stage)
        return stage.get('content') or ''

    try:
        if arm == 'fresh':
            prompt = protocol.PSEUDOCODE_PREPASS_PROMPT + '\n\n' + protocol.build_pseudocode_user_prompt(task)
            proposal = call('pseudocode_prepass', prompt, 8192, 12288, seed)
            if not proposal.strip():
                raise ValueError('fresh induction returned no visible pseudocode')
            prompt = protocol.PSEUDOCODE_CODE_SEED_PROMPT.format(pseudocode=proposal)
            prompt += '\n\n' + protocol.harness.build_task_user_prompt(task)
            content = call('code_seed', prompt, 0, 8192, seed + 1)
        elif arm in ('repair_nothink', 'repair_think4k', 'repair_think4k12k'):
            thinking_budget = 4096 if arm in ('repair_think4k', 'repair_think4k12k') else 0
            total_tokens = 12288 if arm == 'repair_think4k12k' else 8192
            content = call('repair', repair_prompt(item, protocol),
                           thinking_budget, total_tokens, seed)
        else:
            raise ValueError('unknown arm')
        source = protocol._extract_seed_python(content)
        if not source:
            raise ValueError('response contains no complete Python transform')
        if time.time() >= deadline:
            raise TimeoutError('shared diagnostic deadline reached before verification')
        scratch = root / 'workspace'
        protocol.harness.seed_task_code_workspace(
            task, scratch, base_url=args.base_url, model_id=args.model_id,
            include_test_inputs=False, board_encoding='digits')
        (scratch / 'tests.py').write_text(protocol.DETAILED_TRAIN_ONLY_TESTS.replace('__ARC_ROOT__', str(args.runtime)))
        (scratch / 'solver.py').write_text(source)
        result = protocol.execute_task_solver(scratch, bwrap_bin=args.bwrap_bin,
                    sandbox=True, sandbox_network_mode='isolated', test_inputs=[])
        if result.get('candidates') not in (None, []):
            raise ValueError('query execution unexpectedly produced candidates')
        error = result.get('error')
        training_ok = result.get('training_ok') is True
    except Exception as exc:
        source = locals().get('source', '')
        error = f'{type(exc).__name__}: {exc}'
        training_ok = False
    finished = time.time()
    result = {'task_id': item['task_id'], 'source_sample_key': item['source_sample_key'],
              'view': item['view'], 'arm': arm, 'seed': seed,
              'started_unix': started, 'finished_unix': finished,
              'seconds': finished - started, 'training_ok': training_ok,
              'finished_within_budget': finished <= deadline,
              'training_ok_within_budget': training_ok and finished <= deadline,
              'error': error, 'source': source, 'stages': stages,
              'query_inputs_executed': False, 'query_outputs_available': False}
    write_json(root / 'result.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--cohort', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--base-url', required=True)
    p.add_argument('--model-id', required=True)
    p.add_argument('--started-unix', type=float, required=True)
    p.add_argument('--budget', type=float, default=900)
    p.add_argument('--concurrency', type=int, default=30)
    p.add_argument('--arms', nargs='+', choices=ARM_CHOICES, default=list(ARMS),
                   help='arms to interleave; default preserves the historical three-arm run')
    p.add_argument('--bwrap-bin', default='/usr/bin/bwrap')
    args = p.parse_args()
    endpoint = urlparse(args.base_url)
    if endpoint.scheme != 'http' or endpoint.hostname not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('diagnostic requires a loopback model endpoint')
    args.runtime = args.runtime.resolve()
    sys.path.insert(0, str(args.runtime))
    sys.path.insert(0, str(args.runtime / 'scripts'))
    protocol = importlib.import_module('eval_opencode_precommit_reconcile_arc2')
    if Path(protocol.__file__).parent != args.runtime / 'scripts':
        raise ValueError('wrong protocol runtime imported')
    cohort_bytes = args.cohort.read_bytes()
    cohort = json.loads(cohort_bytes)
    for item in cohort['items']:
        checked_task(item['task'])
        if item.get('selected_by') != 'no_training_verified_candidate':
            raise ValueError('unknown cohort selection rule')
    args.root.mkdir(parents=True, exist_ok=False)
    records = []
    interrupted = False
    arms = tuple(args.arms)
    if not arms:
        raise ValueError('at least one arm is required')
    settings = {'schema': 'opencode-failure-replay-v1', 'arms': arms,
                'started_unix': args.started_unix, 'budget_seconds': args.budget,
                'cohort_sha256': hashlib.sha256(cohort_bytes).hexdigest(),
                'concurrency': args.concurrency, 'model_id': args.model_id,
                'scheduled_jobs': len(cohort['items']) * len(arms),
                'cohort_tasks': len(cohort['items']), 'shared_server': True,
                'seed_replicates': 1,
                'arm_token_budgets_equal': False,
                'comparison': ('Training recovery and incremental token cost; '
                               'no isolated throughput or query-score claim.'),
                'isolated_arm_throughput_measured': False,
                'query_inputs_executed': False, 'query_outputs_available': False}

    def checkpoint():
        write_json(args.root / 'records.json', {'settings': settings, 'records': records,
            'completed_jobs': len(records), 'interrupted': interrupted,
            'observed_unix': time.time(), 'training_exact_by_arm': {
                arm: sum(r['arm'] == arm and r['training_ok_within_budget'] for r in records) for arm in arms},
            'late_jobs': sum(not r['finished_within_budget'] for r in records)})

    def terminate(signum, frame):
        nonlocal interrupted
        interrupted = True
        checkpoint()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    checkpoint()
    # Interleave policies for each task so the first admission wave is balanced.
    jobs = [(item, arm) for item in cohort['items'] for arm in arms]
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(run_job, item, arm, args, protocol,
                    args.started_unix + args.budget): (item['task_id'], arm)
                   for item, arm in jobs}
        for future in as_completed(futures):
            records.append(future.result())
            checkpoint()
            print(json.dumps({'completed': len(records), 'scheduled': len(jobs),
                'task_id': records[-1]['task_id'], 'arm': records[-1]['arm'],
                'training_ok': records[-1]['training_ok']}), flush=True)
    (args.root / 'REPLAY_COMPLETE').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
