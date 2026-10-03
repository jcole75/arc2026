#!/usr/bin/env python3
"""Run a frozen matched RLM text/image pair after an explicitly named predecessor."""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import urllib.request


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def validate_public_inputs(plan, bundle):
    """Reject mismatched panels or seeded answers before any queue/GPU action."""
    if not (plan.get('public_eval_comparison') or plan.get('public_eval_single_arm')
            or plan.get('public_eval_shared_pilot')):
        return
    raw = (bundle / 'challenges.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != plan.get('challenge_sha256'):
        raise ValueError('Public challenge hash differs from frozen plan')
    tasks = json.loads(raw)
    baseline = json.loads((bundle / 'empty_baseline.json').read_text())
    if not isinstance(tasks, dict) or not tasks or not isinstance(baseline, dict):
        raise ValueError('Public challenges and baseline must be nonempty task mappings')
    if set(tasks) != set(baseline):
        raise ValueError('Public baseline task IDs differ from challenges')
    if plan.get('task_ids') is not None and set(plan['task_ids']) != set(tasks):
        raise ValueError('Public task IDs differ from frozen plan')
    queries = 0
    for task_id, task in tasks.items():
        tests = task.get('test')
        if not isinstance(tests, list) or not tests:
            raise ValueError(f'Public task {task_id} has no test inputs')
        if any(not isinstance(test, dict) or set(test) != {'input'} for test in tests):
            raise ValueError(f'Public task {task_id} test must contain input only')
        guesses = baseline[task_id]
        if not isinstance(guesses, list) or len(guesses) != len(tests):
            raise ValueError(f'Public baseline query count differs for {task_id}')
        # Match empty_submission() in the generation harness: [[0]] is its
        # explicit undecoded placeholder, not a seeded candidate.
        if any(guess != {'attempt_1': [[0]], 'attempt_2': [[0]]} for guess in guesses):
            raise ValueError(f'Public baseline contains nonempty or invalid attempts for {task_id}')
        queries += len(tests)
    if plan.get('task_count', len(tasks)) != len(tasks):
        raise ValueError('Public task count differs from frozen plan')
    if plan.get('query_count', queries) != queries:
        raise ValueError('Public query count differs from frozen plan')
    if any(arm.get('vision') is True for arm in plan.get('arms', [])):
        from validate_arc_image_admission import validate_image_admission
        validate_image_admission(tasks, cell_size=plan['vision_cell_size'],
                                 max_images=plan['max_images'])


def predecessor_succeeded(prior, marker='GENERATION_EXIT_CODE', *, independent=False):
    """Support a single reference or a completed paired experiment as owner."""
    if not (prior / 'TERMINAL').is_file():
        return False
    if marker == 'TERMINAL' and independent:
        return True
    if marker == 'GENERATION_EXIT_CODE':
        return (prior / marker).is_file() and (prior / marker).read_text().strip() == '0'
    if marker == 'COMPLETED':
        return (prior / marker).is_file() and not (prior / 'FAILED').exists()
    raise ValueError('Unsupported predecessor success marker')


def wait_for_empty_gpu(output, *, query=None, sleep=time.sleep):
    """Wait for capacity without treating a failed observation as an empty GPU."""
    if query is None:
        query = lambda: subprocess.check_output([
            'nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
            text=True, timeout=10)
    while True:
        try:
            lines = [line.strip() for line in query().splitlines() if line.strip()]
            if not lines:
                return
            if not all(line.isdigit() for line in lines):
                raise ValueError('Unrecognized GPU process output')
            state = {'status': 'waiting_for_empty_gpu', 'pids': [int(x) for x in lines]}
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            state = {'status': 'waiting_for_gpu_observation', 'error': str(error)}
        write_json(output / 'GPU_WAIT_STATUS.json', {**state, 'observed_unix': time.time()})
        sleep(5)


def text_admission_preflight(base, model, output):
    """Check long-input admission without shortening the solver's output budget."""
    payload = {'model': model, 'messages': [{'role': 'user',
        'content': ' x' * 40000 + '\nReply with OK.'}], 'max_tokens': 32000,
        'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}
    write_json(output / 'text_admission_request.json', payload)
    started = time.time()
    request = urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=None) as response:
        result = json.load(response)
    write_json(output / 'text_admission_response.json', result)
    choice = (result.get('choices') or [{}])[0]
    prompt_tokens = (result.get('usage') or {}).get('prompt_tokens', 0)
    content = choice.get('message', {}).get('content')
    if (result.get('model') != model or prompt_tokens < 40000
            or choice.get('finish_reason') != 'stop' or not isinstance(content, str) or not content.strip()):
        raise RuntimeError('Long-input admission did not produce a naturally completed, measured response')
    write_json(output / 'text_admission_receipt.json', {'status': 'passed', 'synthetic_only': True,
        'prompt_tokens': prompt_tokens, 'requested_output_tokens': 32000,
        'seconds': time.time() - started, 'meaning': 'Admission only; no ARC score'})


def arm_policy_arguments(arm):
    """Only explicitly preregistered arms may change native summarization."""
    policy = arm.get('compaction_policy', 'default')
    if policy not in ('default', 'qwen27_nonthinking', 'qwen27_nonthinking_matched'):
        raise ValueError('Unknown compaction policy')
    return [] if policy == 'default' else ['--rlm-compaction-policy', policy]


def validate_early_runnable_hypothesis_plan(plan):
    """Validate the plan-wide opt-in before a generation command is built."""
    contract = plan.get('autonomous_artifact_contract', False)
    if type(contract) is not bool:
        raise ValueError('autonomous_artifact_contract must be a boolean')
    early = plan.get('early_runnable_hypothesis', False)
    if type(early) is not bool:
        raise ValueError('early_runnable_hypothesis must be a boolean')
    if early and contract is not True:
        raise ValueError(
            'early_runnable_hypothesis requires autonomous_artifact_contract=true'
        )
    return early


def _append_prompt_treatment_flags(run, plan):
    """Add opt-in prompt/interface flags while leaving legacy argv stable."""
    early = validate_early_runnable_hypothesis_plan(plan)
    contract = plan.get('autonomous_artifact_contract', False)
    compact_skill = plan.get('compact_arc_skill', False)
    if type(compact_skill) is not bool:
        raise ValueError('compact_arc_skill must be a boolean')
    prune_tools = plan.get('prune_unused_opencode_tools', False)
    if type(prune_tools) is not bool:
        raise ValueError('prune_unused_opencode_tools must be a boolean')
    inline_training = plan.get('rlm_inline_training_prompt', False)
    if type(inline_training) is not bool:
        raise ValueError('rlm_inline_training_prompt must be a boolean')
    repeated_guard = plan.get('repeated_observation_guard', False)
    if type(repeated_guard) is not bool:
        raise ValueError('repeated_observation_guard must be a boolean')
    requested = []
    if contract is True:
        requested.append('--autonomous-artifact-contract')
    if early:
        requested.append('--early-runnable-hypothesis')
    if compact_skill:
        if '--structured-synthesis-prompt' in run or '--arc2-agent-skill' in run:
            raise ValueError('compact ARC skill cannot be combined with the structured skill')
        requested.append('--compact-arc-skill')
    if prune_tools:
        requested.append('--prune-unused-opencode-tools')
    if inline_training:
        requested.append('--rlm-inline-training-prompt')
    if repeated_guard:
        requested.append('--repeated-observation-guard')
    if not requested:
        return run
    try:
        insert_at = run.index('--detailed-training-feedback')
    except ValueError as exc:
        raise ValueError('generation command lacks the detailed-training-feedback anchor') from exc
    for flag in requested:
        if flag not in run:
            run.insert(insert_at, flag)
            insert_at += 1
    return run


def _append_single_arm_runtime_flags(run, plan):
    """Append the accepted single-arm runtime policy with strict opt-ins."""
    solver_first = plan.get('solver_tool_first', False)
    if type(solver_first) is not bool:
        raise ValueError('solver_tool_first must be a boolean')
    if solver_first:
        run.append('--solver-tool-first')
    steps = plan.get('max_unmodified_solver_steps')
    if steps is not None:
        if type(steps) is not int or steps < 1:
            raise ValueError('max_unmodified_solver_steps must be a positive integer')
        run.extend(['--max-unmodified-solver-steps', str(steps)])
    timeout = plan.get('no_write_rescue_timeout')
    if timeout is not None:
        run.extend(['--no-write-rescue-timeout', str(timeout)])
        run.extend(['--no-write-rescue-variant', str(plan.get('no_write_rescue_variant', 'xhigh'))])
        rescue_steps = plan.get('no_write_rescue_max_steps', 0)
        if type(rescue_steps) is not int or rescue_steps < 0:
            raise ValueError('no_write_rescue_max_steps must be a nonnegative integer')
        run.extend(['--no-write-rescue-max-steps', str(rescue_steps)])
        disable = plan.get('no_write_rescue_disable_thinking', False)
        if type(disable) is not bool:
            raise ValueError('no_write_rescue_disable_thinking must be a boolean')
        if disable:
            run.append('--no-write-rescue-disable-thinking')
    return run


def _append_generic_arc_dsl_flag(run, plan, bundle):
    """Expose only a validated, bundle-local generic primitive source."""
    relative = plan.get('generic_arc_dsl_bundle_subdir')
    if relative is None:
        return run
    if relative != 'third_party/arc_dsl_generic':
        raise ValueError('generic ARC-DSL source must use the pinned bundle subdirectory')
    source = bundle / relative
    pinned_hashes = {
        'LICENSE': '6f85db3b07ba2c63579f35419820732c5e7eef8ba8f5f1516acaa4bfe0285ec1',
        'arc_types.py': '139d189d40fe7bfb6a70f3d8bfe6bc71dda340b0d2c4d13b459015d7a8794ec3',
        'constants.py': '8f89201bbc565325d78095f22c8984b202c587ceca2999c22718d8ffb6cc09fa',
        'dsl.py': '1589a0a036c9378e5708d1d8393152bbde71b115b9d9f4486822d98fcad0bb3a',
    }
    expected = {'SOURCE_RECEIPT.json', *pinned_hashes}
    if not source.is_dir() or {p.name for p in source.iterdir()} != expected:
        raise ValueError('generic ARC-DSL bundle source must contain exactly the pinned generic files')
    if any(p.is_symlink() or not p.is_file() for p in source.iterdir()):
        raise ValueError('generic ARC-DSL bundle source contains a symlink or non-file')
    receipt = json.loads((source / 'SOURCE_RECEIPT.json').read_text())
    if receipt.get('commit') != '635de4902a5fb4e376f27333feaa396d3f5dfdcb':
        raise ValueError('generic ARC-DSL source revision differs from pinned commit')
    files = receipt.get('files')
    if not isinstance(files, list) or len(files) != len(pinned_hashes):
        raise ValueError('generic ARC-DSL receipt must list exactly the pinned generic files')
    by_name = {entry.get('name'): entry for entry in files if isinstance(entry, dict)}
    if set(by_name) != set(pinned_hashes) or len(by_name) != len(files):
        raise ValueError('generic ARC-DSL receipt must list exactly the pinned generic files')
    if not {'solvers.py', 'tests.py'}.issubset(set(receipt.get('excluded') or [])):
        raise ValueError('generic ARC-DSL receipt lacks task-specific solver exclusions')
    for name, expected_hash in pinned_hashes.items():
        path = source / name
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        entry = by_name[name]
        if (actual_hash != expected_hash or entry.get('sha256') != expected_hash
                or entry.get('bytes') != path.stat().st_size):
            raise ValueError(f'generic ARC-DSL source content mismatch: {name}')
    run.extend(['--generic-arc-dsl-source', str(source)])
    return run


def _append_job_order_flag(run, plan, bundle=None):
    """Select a frozen label-free admission policy only when opted in."""
    order = plan.get('job_order')
    if order is None:
        return run
    if order not in ('visible-sjf', 'explicit'):
        raise ValueError('matched admission order must use visible-sjf or explicit')
    if '--job-order' in run:
        index = run.index('--job-order')
        if index + 1 >= len(run):
            raise ValueError('generation command has an incomplete job-order flag')
        run[index + 1] = order
    else:
        run.extend(['--job-order', order])
    manifest = plan.get('job_order_manifest')
    if order == 'explicit':
        dynamic = plan.get('dynamic_loo_priority_screen')
        if dynamic is not None:
            if not isinstance(dynamic, dict) or dynamic.get('enabled') is not True:
                raise ValueError('dynamic LOO priority screen must be an enabled object')
            if manifest != 'runtime_loo_priority' or bundle is None:
                raise ValueError('dynamic LOO priority requires its runtime manifest sentinel')
            folder = Path(run[run.index('--output') + 1]).parents[1]
            manifest_path = folder / 'loo_priority_screen' / 'task_order_manifest.json'
        elif manifest == 'task_order_manifest.json' and bundle is not None:
            manifest_path = Path(bundle) / manifest
        else:
            raise ValueError('explicit admission order requires the frozen task-order manifest or dynamic LOO manifest')
        if '--job-order-manifest' in run:
            raise ValueError('generation command already sets a job-order manifest')
        run.extend(['--job-order-manifest', str(manifest_path)])
    elif manifest is not None:
        raise ValueError('job-order manifest requires explicit admission order')
    return run


def validate_dynamic_loo_priority_screen(plan, bundle):
    """Validate the frozen label-safe runtime-screen contract."""
    config = plan.get('dynamic_loo_priority_screen')
    if config is None:
        return None
    if not isinstance(config, dict) or config.get('enabled') is not True:
        raise ValueError('dynamic_loo_priority_screen must be an enabled object')
    if plan.get('job_order') != 'explicit' or plan.get('job_order_manifest') != 'runtime_loo_priority':
        raise ValueError('dynamic LOO priority requires explicit runtime job order')
    if len(plan.get('arms') or []) != 1 or plan['arms'][0].get('vision') is not False:
        raise ValueError('dynamic LOO priority requires one text-only arm')
    seeds = config.get('seeds')
    if (not isinstance(seeds, list) or len(seeds) != 2
            or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != 2):
        raise ValueError('dynamic LOO priority requires two distinct integer seeds')
    for key in ('concurrency', 'max_tokens', 'order_seed'):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f'dynamic LOO priority {key} must be a positive integer')
    if config['concurrency'] > int(plan.get('concurrency', 0)):
        raise ValueError('screen concurrency exceeds frozen generation concurrency')
    main_tasks = json.loads((bundle / 'challenges.json').read_text())
    paths = {}
    for role in ('masked_challenges', 'heldout_training_solutions'):
        relative = config.get(role)
        if not isinstance(relative, str) or Path(relative).name != relative:
            raise ValueError(f'dynamic LOO priority {role} must be a bundle filename')
        path = bundle / relative
        expected = config.get(role + '_sha256')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'dynamic LOO priority {role} hash mismatch')
        paths[role] = path
    masked = json.loads(paths['masked_challenges'].read_text())
    solutions = json.loads(paths['heldout_training_solutions'].read_text())
    if set(masked) != set(main_tasks) or set(solutions) != set(main_tasks):
        raise ValueError('dynamic LOO priority task set differs from public challenges')
    if any(len(task.get('test') or []) != 1 for task in masked.values()):
        raise ValueError('each LOO masked challenge must have exactly one held-out input')
    if any(len(targets) != 1 for targets in solutions.values()):
        raise ValueError('each LOO task must have exactly one held-out training output')
    return {**config, **paths}


def run_dynamic_loo_priority_screen(plan, bundle, folder, base_url, config):
    """Run two fresh LOO samples and materialize the runtime order receipt."""
    if config is None:
        return None
    screen_root = folder / 'loo_priority_screen'
    screen_root.mkdir(exist_ok=False)
    started = time.time()
    receipts = []
    for index, seed in enumerate(config['seeds'], 1):
        output = screen_root / f'sample{index}'
        command = [
            str(plan['python']), '-u', str(bundle / 'scripts/run_arc2_loo_direct_grid_v1.py'),
            '--challenges', str(config['masked_challenges']),
            '--solutions', str(config['heldout_training_solutions']),
            '--base-url', base_url, '--model', str(plan['model_id']),
            '--output-dir', str(output), '--concurrency', str(config['concurrency']),
            '--max-tokens', str(config['max_tokens']), '--seed', str(seed),
        ]
        write_json(screen_root / f'sample{index}_command.json', command)
        with (screen_root / f'sample{index}.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        summary = json.loads((output / 'summary.json').read_text())
        receipts.append(summary)
    manifest = screen_root / 'task_order_manifest.json'
    order_command = [
        str(plan['python']), '-u', str(bundle / 'scripts/build_loo_priority_job_order.py'),
        '--challenges', str(bundle / 'challenges.json'),
        '--sample1', str(screen_root / 'sample1/scored_attempts.jsonl'),
        '--sample2', str(screen_root / 'sample2/scored_attempts.jsonl'),
        '--seed', str(config['order_seed']), '--output', str(manifest),
    ]
    write_json(screen_root / 'order_command.json', order_command)
    subprocess.run(order_command, check=True)
    receipt = {
        'schema': 'opencode-dynamic-loo-priority-screen-v1',
        'status': 'COMPLETE',
        'started_unix': started,
        'completed_unix': time.time(),
        'wall_seconds': time.time() - started,
        'samples': receipts,
        'task_order_manifest': str(manifest),
        'task_order_manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'query_labels_read': False,
    }
    write_json(screen_root / 'SCREEN_RECEIPT.json', receipt)
    (screen_root / 'COMPLETE').write_text(str(time.time()))
    return receipt


EARLY_SOURCE_BUNDLE_FILES = frozenset({
    'scripts/run_nvarc_opencode_fallback.py',
    'scripts/eval_opencode_precommit_reconcile_arc2.py',
    'scripts/opencode_early_snapshot_queue.py',
    'scripts/opencode_early_answer_consumer.py',
    'scripts/opencode_early_answer_worker.py',
    'scripts/opencode_early_submission.py',
    'scripts/opencode_early_candidate_selection.py',
    'scripts/capture_openai_http_traffic.py',
})


def validate_early_source_capture(plan):
    """Validate the paired early-source treatment without contacting a server."""
    capture = plan.get('early_source_capture', False)
    if type(capture) is not bool:
        raise ValueError('early_source_capture must be a boolean')
    arms = plan.get('arms')
    if not isinstance(arms, list) or not arms:
        raise ValueError('plan.arms must be a nonempty list')
    prompt_flags = []
    for arm in arms:
        if not isinstance(arm, dict):
            raise ValueError('each arm must be an object')
        prompt = arm.get('early_source_prompt', False)
        if type(prompt) is not bool:
            raise ValueError('arm.early_source_prompt must be a boolean')
        prompt_flags.append(prompt)
        if prompt and not capture:
            raise ValueError('early_source_prompt requires early_source_capture=true')
    if capture:
        if len(arms) != 2 or sorted(prompt_flags) != [False, True]:
            raise ValueError(
                'early_source_capture requires exactly two arms with one prompted and one baseline arm'
            )
        signatures = [
            {key: value for key, value in arm.items()
             if key not in ('name', 'early_source_prompt')}
            for arm in arms
        ]
        if signatures[0] != signatures[1]:
            raise ValueError(
                'early_source_capture paired arms must differ only in early_source_prompt'
            )
    return capture


def validate_early_source_bundle(bundle):
    """Require the immutable producer/consumer chain when capture is enabled."""
    names = {
        line.split(maxsplit=1)[1].lstrip('*')
        for line in (bundle / 'SHA256SUMS').read_text().splitlines()
        if line.strip()
    }
    missing = sorted(EARLY_SOURCE_BUNDLE_FILES - names)
    if missing:
        raise ValueError(f'early-source bundle is missing manifest entries: {missing}')


def early_source_capture_commands(plan, arm, folder, bundle, started):
    """Build identical capture commands for both arms, differing only by prompt flag."""
    if not plan.get('early_source_capture', False):
        if arm.get('early_source_prompt', False):
            raise ValueError('early_source_prompt requires early_source_capture=true')
        return None
    validate_early_source_capture(plan)
    queue_root = folder / 'early_queue'
    worker_root = folder / 'early_worker'
    checkpoint_root = folder / 'early_checkpoints'
    solver_workspace = folder / 'pilot' / 'scratch'
    generation_args = [
        '--early-source-queue', str(queue_root),
        '--early-source-run-id', str(plan['run_id']),
        '--early-source-provenance', str(bundle / 'PLAN.json'),
    ]
    if arm.get('early_source_prompt', False):
        generation_args.append('--early-source-prompt')
    consumer = [
        str(plan['python']), '-u', str(bundle / 'scripts/opencode_early_answer_consumer.py'),
        '--queue-root', str(queue_root),
        '--output-root', str(worker_root),
        '--solver-workspace', str(solver_workspace),
        '--watch', '--terminal-marker', str(folder / 'GENERATION_TERMINAL'),
        '--poll-seconds', '1', '--max-workers', '2',
        '--worker-sandbox-backend', 'bubblewrap',
        '--worker-bwrap-bin', str(plan.get('worker_bwrap_bin', '/usr/bin/bwrap')),
        '--checkpoint-root', str(checkpoint_root),
        '--challenges', str(bundle / 'challenges.json'),
        '--run-id', str(plan['run_id']),
        '--run-started-unix', str(started),
    ]
    return {
        'generation_args': generation_args,
        'consumer': consumer,
        'queue_root': queue_root,
        'worker_root': worker_root,
        'checkpoint_root': checkpoint_root,
        'solver_workspace': solver_workspace,
    }


def _empty_checkpoint(checkpoint_root):
    for marker in sorted((checkpoint_root / 'snapshots').glob('*/COMPLETE.json')):
        receipt_path = marker.parent / 'receipt.json'
        try:
            receipt = json.loads(receipt_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if receipt.get('available_queries') == 0:
            return marker
    return None


def wait_for_initial_checkpoint(consumer, checkpoint_root, output, *, sleep=time.sleep):
    """Wait for the consumer's durable empty checkpoint before generation."""
    checkpoint_root = Path(checkpoint_root)
    while True:
        marker = _empty_checkpoint(checkpoint_root)
        if marker is not None:
            write_json(output / 'EARLY_CAPTURE_STATUS.json', {
                'status': 'initial_empty_checkpoint_ready',
                'checkpoint': str(marker), 'observed_unix': time.time(),
            })
            return marker
        exit_code = consumer.poll()
        if exit_code is not None:
            raise RuntimeError(
                f'early-answer consumer terminated before initial checkpoint: {exit_code}'
            )
        write_json(output / 'EARLY_CAPTURE_STATUS.json', {
            'status': 'waiting_for_initial_empty_checkpoint',
            'observed_unix': time.time(), 'consumer_exit_code': None,
        })
        sleep(1)


def wait_for_generation_health(process, base, output, *, consumer=None, probe=None,
                               clock=time.time, sleep=time.sleep):
    """Wait for generation and observe the paired consumer while it is live.

    A consumer that exits before the generation terminal marker is an
    infrastructure failure: fail visibly while preserving the source and
    worker records already written by that consumer.
    """
    if probe is None:
        probe = model_health
    while process.poll() is None:
        consumer_observation = None
        if consumer is not None:
            try:
                consumer_exit = consumer.poll()
            except (OSError, subprocess.SubprocessError) as error:
                # A failed observation is not evidence that the owned
                # consumer exited. Preserve the fact and retry while the
                # generation process remains live.
                consumer_observation = {
                    'status': 'observation_error', 'error': str(error)}
                consumer_exit = None
            else:
                consumer_observation = {'status': 'alive'}
            if consumer_exit is not None:
                write_json(output / 'GENERATION_STATUS.json', {
                    'status': 'consumer_terminated_during_generation',
                    'observed_unix': clock(),
                    'health': {'status': 'not_checked'},
                    'consumer_exit_code': consumer_exit,
                    'generation_exit_code': None,
                })
                raise RuntimeError(
                    'early-answer consumer terminated before generation terminal marker: '
                    f'{consumer_exit}'
                )
        try:
            probe(base)
            health = {'status': 'ready'}
        except OSError as error:
            health = {'status': 'observation_error', 'error': str(error)}
        write_json(output / 'GENERATION_STATUS.json', {
            'status': 'running', 'observed_unix': clock(),
            'health': health, 'consumer': consumer_observation,
            'generation_exit_code': None,
        })
        sleep(5)
    result = process.poll()
    write_json(output / 'GENERATION_STATUS.json', {
        'status': 'terminal', 'observed_unix': clock(),
        'health': {'status': 'terminal_observed'}, 'generation_exit_code': result,
    })
    return result


def run_generation_with_capture(command, env, log, output, base, consumer, *,
                                popen=None, probe=None, sleep=time.sleep):
    """Run generation, publish its terminal marker, and drain the consumer."""
    if popen is None:
        popen = subprocess.Popen
    process = popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        generation_exit = wait_for_generation_health(
            process, base, output, consumer=consumer, probe=probe, sleep=sleep
        )
        (output / 'GENERATION_EXIT_CODE').write_text(str(generation_exit))
        (output / 'GENERATION_FROZEN').write_text(str(time.time()))
        # The marker is published before waiting so source snapshots emitted at
        # the generation boundary are included in the consumer's drain.
        (output / 'GENERATION_TERMINAL').write_text(str(time.time()))
        consumer_exit = consumer.wait()
        write_json(output / 'EARLY_CAPTURE_STATUS.json', {
            'status': 'drained', 'consumer_exit_code': consumer_exit,
            'observed_unix': time.time(),
        })
        return process, generation_exit, consumer_exit
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise


def model_health(base):
    with urllib.request.urlopen(base + '/health', timeout=2):
        return True


def container_state(container):
    result = subprocess.run(
        ['sudo', 'docker', 'inspect', '--format', '{{json .State}}', container],
        capture_output=True, text=True, timeout=10, check=True)
    return json.loads(result.stdout)


def wait_for_model(base, container, output, started, *, probe=model_health,
                   inspect=container_state, clock=time.time, sleep=time.sleep):
    """Observe startup without treating slow compilation as a failed server.

    A failed health/inspection observation is not permission to stop a live
    process. Only an authoritative terminal container state fails startup;
    extended waits remain visible for diagnosis in STARTUP_STATUS.json.
    """
    while True:
        elapsed = clock() - started
        try:
            if probe(base):
                write_json(output / 'STARTUP_STATUS.json', {
                    'status': 'ready', 'elapsed_seconds': elapsed})
                return
        except OSError:
            pass
        try:
            state = inspect(container)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            state = {'status_observation_error': str(error)}
        write_json(output / 'STARTUP_STATUS.json', {
            'status': 'waiting_for_health', 'elapsed_seconds': elapsed,
            'slow_startup': elapsed > 600, 'container_state': state,
            'automatic_startup_deadline': None})
        if state.get('Status') in ('exited', 'dead'):
            raise RuntimeError(f'Model server terminated during startup: {state}')
        sleep(3)


def vision_preflight(base, model, output):
    """Check real model image admission using synthetic input, not evaluation tasks."""
    from render_arc_visual_task import render_task
    panel = render_task({'train': [{'input': [[2, 1]], 'output': [[1, 2]]}],
                         'test': [{'input': [[3, 4]]}]}, cell_size=32, separate_boards=True)[0]
    payload = {'model': model, 'messages': [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'Briefly describe the colored cells shown in this grid image.'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(panel['png']).decode()}},
    ]}], 'max_tokens': 256, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}
    write_json(output / 'vision_preflight_request.json', payload)
    started = time.time()
    request = urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
    # The first image request can trigger compilation after /health is ready.
    # Do not turn a slow admission probe into a deadline that tears down the
    # owned server in the caller's finally block. Transport/server failures
    # still raise normally; this synthetic request is not an ARC solve.
    with urllib.request.urlopen(request, timeout=None) as response:
        result = json.load(response)
    write_json(output / 'vision_preflight_response.json', result)
    if result.get('model') != model:
        raise RuntimeError('Synthetic preflight response identified a different model')
    content = (result.get('choices') or [{}])[0].get('message', {}).get('content')
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError('Synthetic vision preflight produced no delivered content')
    write_json(output / 'vision_preflight_receipt.json', {'status': 'passed', 'seconds': time.time() - started,
        'synthetic_only': True, 'image_count': 1, 'image_sha256': panel['sha256'],
        'meaning': 'Image accepted and model content delivered; not an ARC accuracy result'})


def _append_passive_candidate_flags(run, plan):
    """Forward the same disclosed prompt to both arms and a bounded host worker to treatment."""
    disclosed = plan.get('passive_candidate_prompt', False)
    if type(disclosed) is not bool:
        raise ValueError('passive_candidate_prompt must be boolean')
    capture = plan.get('passive_candidate_capture')
    if capture is None and not disclosed:
        return run
    if disclosed:
        run.append('--passive-candidate-prompt')
    if capture is None:
        return run
    if not disclosed or not isinstance(capture, dict):
        raise ValueError('passive capture requires matched prompt disclosure and explicit limits')
    if not (plan.get('public_eval_comparison') or plan.get('public_eval_single_arm')):
        raise ValueError('passive capture requires an explicit public-evaluation panel')
    workers, max_events = capture.get('workers'), capture.get('max_events')
    timeout, reserve = capture.get('verifier_timeout_seconds'), capture.get('cleanup_reserve_seconds')
    budget = plan.get('external_budget_seconds')
    if (type(workers) is not int or workers < 1 or type(max_events) is not int or max_events < 1
        or type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0
        or type(reserve) not in (float, int) or not math.isfinite(reserve) or reserve <= 0
        or type(budget) not in (float, int) or not math.isfinite(budget) or reserve >= budget):
        raise ValueError('passive capture requires explicit finite limits and cleanup reserve')
    started_path = Path(plan['remote_output']) / 'STARTED'
    started = float(started_path.read_text())
    if not math.isfinite(started):
        raise ValueError('passive capture has no authoritative controller STARTED clock')
    cutoff = started + budget - reserve
    if cutoff <= time.time():
        raise ValueError('passive capture cutoff already elapsed')
    run.extend(['--passive-candidate-cutoff-unix', repr(cutoff),
                '--passive-candidate-workers', str(workers),
                '--passive-candidate-max-events', str(max_events),
                '--passive-candidate-verifier-timeout', str(timeout)])
    return run


def _append_inline_training_feedback_flags(run, plan):
    enabled = plan.get('inline_training_feedback', False)
    if type(enabled) is not bool:
        raise ValueError('inline_training_feedback must be boolean')
    if not enabled:
        return run
    timeout = plan.get('inline_training_feedback_timeout', 30.0)
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or not 0 < timeout <= 120:
        raise ValueError('inline training feedback timeout must be between 0 and 120 seconds')
    if '--detailed-training-feedback' not in run or '--prompt-only-test-inputs' not in run:
        raise ValueError('inline training feedback requires detailed prompt-only training validation')
    run.extend(['--inline-training-feedback', '--inline-training-feedback-timeout', str(timeout)])
    return run


def _append_second_guess_diff_flags(run, plan):
    enabled = plan.get('second_guess_solver_diff', False)
    if type(enabled) is not bool:
        raise ValueError('second_guess_solver_diff must be boolean')
    if not enabled:
        return run
    timeout = plan.get('second_guess_diff_timeout', 120.0)
    max_chars = plan.get('second_guess_diff_max_chars', 6000)
    publish_timeout = plan.get('second_guess_primary_publish_timeout', 15.0)
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or not 0 < timeout <= 300:
        raise ValueError('second-guess diff timeout must be between 0 and 300 seconds')
    if type(max_chars) is not int or not 256 <= max_chars <= 12000:
        raise ValueError('second-guess diff character bound must be between 256 and 12000')
    if (type(publish_timeout) not in (float, int) or not math.isfinite(publish_timeout)
            or publish_timeout <= 0):
        raise ValueError('second-guess primary publish timeout must be positive')
    if '--single-code-only' not in run or '--prompt-only-test-inputs' not in run:
        raise ValueError('second-guess solver diff requires single-code prompt-only execution')
    run.extend(['--second-guess-solver-diff', '--second-guess-diff-timeout', str(timeout),
                '--second-guess-diff-max-chars', str(max_chars),
                '--second-guess-primary-publish-timeout', str(publish_timeout)])
    return run


def generation_command(plan, arm, folder, bundle):
    """Select a frozen policy without changing the legacy vision pair."""
    validate_early_runnable_hypothesis_plan(plan)
    if plan.get('public_eval_comparison'):
        try:
            from opencode_matched_eval_policy import build_generation_command
        except ModuleNotFoundError:
            from scripts.opencode_matched_eval_policy import build_generation_command
        return _append_second_guess_diff_flags(_append_inline_training_feedback_flags(_append_passive_candidate_flags(_append_job_order_flag(_append_generic_arc_dsl_flag(
            _append_prompt_treatment_flags(build_generation_command(plan, arm, folder, bundle), plan),
            plan, bundle,
        ), plan, bundle), plan), plan), plan)
    if plan.get('single_arm_command_reference') == 'matched_public_rlm_plus_compaction':
        try:
            from opencode_matched_eval_policy import build_generation_command
        except ModuleNotFoundError:
            from scripts.opencode_matched_eval_policy import build_generation_command
        builder_plan = dict(plan)
        builder_plan['public_eval_comparison'] = True
        run = build_generation_command(
            builder_plan,
            {'name': arm['name'], 'policy': 'rlm', 'vision': False},
            folder,
            bundle,
        )
        _append_single_arm_runtime_flags(run, plan)
        run.extend(arm_policy_arguments(arm))
        if bool(arm.get('native_compaction_continue', False)):
            run.append('--native-compaction-continue')
        return _append_second_guess_diff_flags(_append_inline_training_feedback_flags(
            _append_passive_candidate_flags(_append_job_order_flag(_append_generic_arc_dsl_flag(
                _append_prompt_treatment_flags(run, plan), plan, bundle,
            ), plan, bundle), plan), plan), plan)
    run = [plan['python'], '-u', str(bundle / 'scripts/run_nvarc_opencode_fallback.py'),
        '--single-code-only', '--airv-mode', 'single', '--prompt-only-test-inputs',
        '--disable-runtime-recovery', '--disable-direct-candidates', '--rlm-training-context',
        '--no-task-timeout', '--deadline-seconds', '0', '--final-buffer-seconds', '0',
        '--context-size', '65536', '--output-limit', '32768', '--opencode-variant', 'xhigh',
        '--stop-on-training-pass', '--detailed-training-feedback', '--concurrency', '15',
        '--challenges', str(bundle / 'challenges.json'), '--nvarc-submission', str(bundle / 'empty_baseline.json'),
        '--output', str(folder / 'pilot/submission.json'), '--records-output', str(folder / 'pilot/records.json'),
        '--scratch-root', str(folder / 'pilot/scratch'), '--base-url', f"http://127.0.0.1:{plan['capture_port']}",
        '--model-id', plan['model_id'], '--opencode-bin', plan['opencode'], '--bwrap-bin', '/usr/bin/bwrap',
        '--opencode-sandbox', '--sandbox-network-mode', 'isolated']
    _append_prompt_treatment_flags(run, plan)
    if arm['vision']:
        run.extend(['--rlm-vision', '--rlm-vision-cell-size', '32'])
    run.extend(arm_policy_arguments(arm))
    return _append_second_guess_diff_flags(_append_inline_training_feedback_flags(_append_passive_candidate_flags(
        _append_job_order_flag(_append_generic_arc_dsl_flag(run, plan, bundle), plan, bundle), plan), plan), plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    manifest_hash = hashlib.sha256((bundle / 'SHA256SUMS').read_bytes()).hexdigest()
    plan = json.loads((bundle / 'PLAN.json').read_text())
    validate_public_inputs(plan, bundle)
    validate_early_runnable_hypothesis_plan(plan)
    dynamic_loo_priority = validate_dynamic_loo_priority_screen(plan, bundle)
    if plan.get('shared_task_slots') is not None:
        from run_rlm_shared_pair import validate_shared_plan
        validate_shared_plan(plan)
    early_source_capture = validate_early_source_capture(plan)
    if early_source_capture:
        validate_early_source_bundle(bundle)
    if plan.get('public_eval_comparison'):
        if plan.get('shared_task_slots') is not None or early_source_capture:
            raise ValueError('Matched public evaluation requires isolated sequential arms')
        # Validate all arm commands before writing QUEUED or contacting Docker.
        for arm in plan['arms']:
            generation_command(plan, arm, Path(plan['remote_output']) / arm['name'], bundle)
    root = Path(plan['remote_output'])
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / 'STARTED').exists():
        raise RuntimeError('Existing pair cannot be restarted in place')
    (root / 'QUEUED').write_text(str(time.time()))
    prior = Path(plan['predecessor'])
    while not (prior / 'TERMINAL').is_file():
        time.sleep(5)
    # A predecessor failure is not permission to start another GPU workload.
    if not predecessor_succeeded(prior, plan.get('predecessor_success_marker', 'GENERATION_EXIT_CODE'),
            independent=plan.get('predecessor_failure_policy') == 'continue_independent_after_terminal'):
        write_json(root / 'BLOCKED.json', {'reason': 'Predecessor did not finish normally', 'prior': str(prior)})
        return
    wait_for_empty_gpu(root)
    if hashlib.sha256((bundle / 'SHA256SUMS').read_bytes()).hexdigest() != manifest_hash:
        raise RuntimeError('Frozen manifest changed while queued')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    source = json.loads(subprocess.check_output(['sudo', 'docker', 'inspect', plan['source_container']], text=True))[0]
    if plan.get('expected_source_image') and source['Image'] != plan['expected_source_image']:
        raise ValueError('Source image differs from frozen plan')
    mounts = sorted((m['Source'], m['Destination'], m['Type']) for m in source['Mounts'])
    if plan.get('expected_source_mounts') and mounts != [tuple(m) for m in plan['expected_source_mounts']]:
        raise ValueError('Source mounts differ from frozen plan')
    if source['Config']['Entrypoint'] != ['vllm', 'serve']:
        raise ValueError('Unexpected model server entrypoint')
    command = list(source['Config']['Cmd'])
    if plan.get('expected_source_command') and command != plan['expected_source_command']:
        raise ValueError('Source command differs from frozen plan')
    if '--language-model-only' in command:
        command.remove('--language-model-only')
    changes = {'--port': str(plan['model_port']), '--max-model-len': str(plan.get('server_context_limit', 262144)), '--max-num-seqs': '15',
        '--max-num-batched-tokens': '32768', '--kv-cache-memory-bytes': str(40 * 1024**3)}
    for flag, value in changes.items():
        if flag in command:
            command[command.index(flag) + 1] = value
        else:
            command.extend([flag, value])
    if '--limit-mm-per-prompt' in command:
        raise ValueError('Unexpected existing multimodal configuration; inspect it before proceeding')
    command.extend(['--limit-mm-per-prompt', json.dumps({'image': {
        'count': plan['max_images'], 'width': 1024, 'height': 1024}, 'video': 0})])
    create = ['sudo', 'docker', 'create', '--name', plan['container'], '--gpus', 'all', '--ipc', 'host', '--network', 'host']
    for mount in source['Mounts']:
        if mount['Type'] != 'bind':
            raise ValueError('Unexpected model mount')
        create.extend(['-v', mount['Source'] + ':' + mount['Destination'] + ':ro'])
    for env in source['Config'].get('Env', []):
        if env.startswith(('VLLM_', 'HF_HUB_OFFLINE=')):
            create.extend(['-e', env])
    create.extend([source['Image'], *command])
    subprocess.run(create, check=True, stdout=(root / 'container_id.txt').open('w'))
    write_json(root / 'server_command.json', command)
    write_json(root / 'server_identity.json', {'docker_image_id': source['Image'],
        'source_container': plan['source_container'], 'model_id': plan['model_id'],
        'mounts': [{'source': m['Source'], 'destination': m['Destination']} for m in source['Mounts']]})
    (root / 'STARTED').write_text(str(time.time()))
    try:
        if plan.get('shared_task_slots') is not None:
            from run_rlm_shared_pair import run_shared_pair
            run_shared_pair(plan, root, bundle)
            (root / 'COMPLETED').write_text(str(time.time()))
            return
        for arm in plan['arms']:
            folder = root / arm['name']
            folder.mkdir(exist_ok=False)
            started = time.time()
            (folder / 'GLOBAL_STARTED_UNIX').write_text(str(started))
            (folder / 'STARTED').write_text(str(started))
            proxy = None
            consumer = None
            generation = None
            generation_started = False
            capture_commands = early_source_capture_commands(
                plan, arm, folder, bundle, started
            )
            if capture_commands is not None:
                for path in (
                    capture_commands['queue_root'], capture_commands['worker_root'],
                    capture_commands['checkpoint_root'], capture_commands['solver_workspace'],
                ):
                    path.mkdir(parents=True, exist_ok=True)
            try:
                subprocess.run(['sudo', 'docker', 'start', plan['container']], check=True,
                    stdout=(folder / 'server_start.txt').open('w'))
                base = f"http://127.0.0.1:{plan['model_port']}"
                wait_for_model(base, plan['container'], folder, started)
                (folder / 'READY').write_text(str(time.time()))
                vision_preflight(base, plan['model_id'], folder)
                if plan.get('long_input_admission_preflight'):
                    text_admission_preflight(base, plan['model_id'], folder)
                run_dynamic_loo_priority_screen(
                    plan, bundle, folder, base, dynamic_loo_priority
                )
                proxy_command = [plan['python'], '-u', str(bundle / 'scripts/capture_openai_http_traffic.py'),
                    '--listen-host', '127.0.0.1', '--listen-port', str(plan['capture_port']),
                    '--upstream-host', '127.0.0.1', '--upstream-port', str(plan['model_port']),
                    '--capture-root', str(folder / 'http_capture')]
                proxy = subprocess.Popen(proxy_command, stdout=(folder / 'proxy.log').open('w'), stderr=subprocess.STDOUT)
                for _ in range(60):
                    if proxy.poll() is not None:
                        raise RuntimeError('Capture proxy failed')
                    if 'capture_proxy_ready' in (folder / 'proxy.log').read_text():
                        break
                    time.sleep(1)
                else:
                    raise RuntimeError('Capture proxy not ready')
                run = generation_command(plan, arm, folder, bundle)
                if capture_commands is not None:
                    run.extend(capture_commands['generation_args'])
                import os
                env = {**os.environ, 'ARC_OPENCODE_SAMPLING_SEED': str(plan['seed']),
                       'PATH': str(Path(plan['python']).parent) + ':' + os.environ['PATH']}
                write_json(folder / 'command.json', run)
                if capture_commands is not None:
                    write_json(folder / 'early_source_commands.json', {
                        'early_source_capture': True,
                        'early_source_prompt': bool(arm.get('early_source_prompt', False)),
                        'generation_args': capture_commands['generation_args'],
                        'consumer': capture_commands['consumer'],
                        'worker_sandbox_backend': 'bubblewrap',
                    })
                    consumer = subprocess.Popen(
                        capture_commands['consumer'], cwd=bundle, env=env,
                        stdout=(folder / 'early_consumer.log').open('w'),
                        stderr=subprocess.STDOUT,
                    )
                    wait_for_initial_checkpoint(
                        consumer, capture_commands['checkpoint_root'], folder
                    )
                with (folder / 'pilot.log').open('w') as log:
                    if capture_commands is None:
                        result = subprocess.run(run, env=env, stdout=log, stderr=subprocess.STDOUT)
                        generation_exit = result.returncode
                    else:
                        generation_started = True
                        generation, generation_exit, consumer_exit = run_generation_with_capture(
                            run, env, log, folder, base, consumer, sleep=time.sleep
                        )
                if capture_commands is None:
                    (folder / 'GENERATION_EXIT_CODE').write_text(str(generation_exit))
                    (folder / 'GENERATION_FROZEN').write_text(str(time.time()))
                    (folder / 'GENERATION_TERMINAL').write_text(str(time.time()))
                    consumer_exit = None
                clock = {
                    'startup_inclusive_elapsed_seconds': time.time() - started,
                    'generation_exit_code': generation_exit,
                    'budget_seconds': None,
                    'root_task_deadline': None,
                }
                if capture_commands is not None:
                    clock.update({'consumer_exit_code': consumer_exit,
                                  'early_source_capture': True})
                write_json(folder / 'CLOCK.json', clock)
                if generation_exit:
                    raise RuntimeError(f"Arm {arm['name']} failed; inspect before another arm")
                if consumer_exit:
                    raise RuntimeError(f"Arm {arm['name']} early-answer consumer failed")
                (folder / 'COMPLETED').write_text(str(time.time()))
            finally:
                if generation is not None and generation.poll() is None:
                    generation.terminate()
                    try:
                        generation.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        generation.kill()
                        generation.wait()
                if consumer is not None and consumer.poll() is None:
                    if (folder / 'GENERATION_TERMINAL').is_file() and generation_started:
                        # Preserve the terminal drain even when a later status
                        # assertion fails. There is no arbitrary CPU deadline.
                        consumer.wait()
                    else:
                        consumer.terminate()
                        try:
                            consumer.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            consumer.kill()
                            consumer.wait()
                if proxy is not None:
                    proxy.terminate()
                    try:
                        proxy.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proxy.kill(); proxy.wait()
                with (folder / 'server.log').open('w') as log:
                    subprocess.run(['sudo', 'docker', 'logs', plan['container']], stdout=log, stderr=subprocess.STDOUT)
                subprocess.run(['sudo', 'docker', 'stop', '--time', '30', plan['container']],
                    stdout=(folder / 'server_stop.txt').open('w'), check=True)
                (folder / 'TERMINAL').write_text(str(time.time()))
        (root / 'COMPLETED').write_text(str(time.time()))
    finally:
        (root / 'TERMINAL').write_text(str(time.time()))


if __name__ == '__main__':
    main()
