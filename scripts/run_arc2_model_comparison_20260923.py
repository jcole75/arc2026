#!/usr/bin/env python3
"""Verified, explicit-policy ARC2 canary or sequential matched model evaluation."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
import signal
from pathlib import Path
import subprocess
import time
import urllib.request

from rlvr_core import DATA, PYTHON, SETUP, digest, read_json, write_json, validate_development
from rlvr_eval_policy import (POLICY, evaluation_command, validate_evaluation_source,
                              audit_evaluation_records, audit_evaluation_capture)
from rlvr_integrity import completed_coverage
from run_rlvr_harness_continuation_20260920 import environment, gpu_idle, stop_owned
from run_rlvr_matched_dev32_20260922 import score_submission

IMAGE = 'sha256:785fd756b4ae1cacda7612cb859dbf227330e8ced9a6fdea42e9379128bebce0'
BASE = Path('/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4')
CANDIDATE = Path('/lambda/nfs/east-3/arc2026-drm/models/ThinkingCap-Qwen3.8-27B-NVFP4-f0d598e')
DATASET_SHA = 'd25726444c56b51844f7a652ab984e88f832fdbc154b59f585186ded437245cc'
CANARY_TASK = '007bbfb7'
CHECKPOINT = Path('/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r29_20260922/work/campaign/update_074')
ADAPTER_SHA = '33e822f1176f26f24ffe6cfe0caa912eacba592a9394bdc4b7a2cea9fcb59127'
ADAPTER_CONFIG_SHA = '72b63b148a8f8b1029c11abeb2d40d6740ea672700518fd5838d40d9080e2099'


def checkpoint_identity(checkpoint=CHECKPOINT):
    result = read_json(checkpoint/'RESULT.json')
    adapter = checkpoint/'policy_adapter'
    observed = {'adapter_sha256': digest(adapter/'adapter_model.safetensors'),
                'adapter_config_sha256': digest(adapter/'adapter_config.json'),
                'optimizer_sha256': digest(checkpoint/'optimizer.pt')}
    if (result.get('status') != 'PASS' or result.get('optimizer_updates') != 74
            or not result.get('optimizer_state_preserved')
            or observed['adapter_sha256'] != ADAPTER_SHA
            or result.get('adapter_sha256') != ADAPTER_SHA
            or observed['adapter_config_sha256'] != ADAPTER_CONFIG_SHA
            or observed['optimizer_sha256'] != result.get('optimizer_sha256')):
        raise ValueError('checkpoint74 adapter/optimizer identity gate failed')
    return {'checkpoint': str(checkpoint), 'adapter': str(adapter), **observed}


def require_model_route(capture, model_id):
    if capture.get('model_ids') != [model_id]:
        raise ValueError('captured requests were routed to a different model or adapter')


def serving_adapter_identity(path, expected_sha, checkpoint):
    receipt = read_json(path/'EXPORT_RECEIPT.json')
    mapping = receipt.get('tensor_mapping', [])
    old = 'base_model.model.model.layers.'
    new = 'base_model.model.model.language_model.layers.'
    if (receipt.get('status') != 'VERIFIED' or receipt.get('tensor_values_bitwise_equal') is not True
            or receipt.get('original_adapter_sha256') != checkpoint['adapter_sha256']
            or receipt.get('adapter_sha256') != expected_sha
            or digest(path/'adapter_model.safetensors') != expected_sha
            or digest(path/'adapter_config.json') != checkpoint['adapter_config_sha256']
            or receipt.get('tensor_count') != 992 or len(mapping) != 992
            or len({a for a, _ in mapping}) != 992 or len({b for _, b in mapping}) != 992
            or any(not a.startswith(old) or b != new+a[len(old):] for a, b in mapping)):
        raise ValueError('serving adapter namespace/value identity gate failed')
    return {'path': str(path), 'adapter_sha256': expected_sha,
            'export_receipt_sha256': digest(path/'EXPORT_RECEIPT.json'),
            'original_adapter_sha256': checkpoint['adapter_sha256'],
            'tensor_count': 992, 'tensor_values_bitwise_equal': True}


def logprob_difference(base, adapted):
    first = base['choices'][0]['logprobs']['content']
    second = adapted['choices'][0]['logprobs']['content']
    if not first or not second:
        raise ValueError('missing adapter-effect log probabilities')
    maximum, sets_changed, compared, divergence = 0.0, False, 0, None
    for position, (a, b) in enumerate(zip(first, second)):
        left, right = ({x['token']: x['logprob'] for x in row['top_logprobs']} for row in (a, b))
        if not left or not right or not all(math.isfinite(x) for x in [*left.values(), *right.values()]):
            raise ValueError('invalid adapter-effect log probabilities')
        compared += 1
        common = left.keys() & right.keys()
        maximum = max(maximum, max((abs(left[t]-right[t]) for t in common), default=0))
        sets_changed |= left.keys() != right.keys()
        if a.get('token') != b.get('token'):
            divergence = position
            break  # Later logits would condition on different generated prefixes.
    return {'top_token_set_changed': sets_changed,
            'maximum_common_logprob_difference': maximum,
            'shared_context_positions_compared': compared, 'first_token_divergence': divergence}


def adapter_effect_gate(folder):
    """Unscored fixed text only: prove the registered adapter affects logits."""
    probes = []
    for prompt in ('Compute 19 times 23.', 'Describe how to rotate a small integer grid clockwise.'):
        replies = {}
        for label, model_id in (('base', 'qwen38-nvfp4'), ('adapted', 'checkpoint74'), ('base_repeat', 'qwen38-nvfp4')):
            body = {'model': model_id, 'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': 64, 'temperature': 0, 'seed': 2026092301,
                    'logprobs': True, 'top_logprobs': 10,
                    'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': 'xhigh'}}
            request = urllib.request.Request('http://127.0.0.1:18081/v1/chat/completions',
                data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=45) as response:
                replies[label] = json.load(response)
        probes.append({'prompt': prompt, 'responses': replies,
                       'difference': logprob_difference(replies['base'], replies['adapted']),
                       'base_repeat': logprob_difference(replies['base'], replies['base_repeat'])})
    def repeat_stable(p):
        repeat = p['base_repeat']
        return (not repeat['top_token_set_changed'] and repeat['first_token_divergence'] is None
                and repeat['maximum_common_logprob_difference'] <= 1e-6)
    passed = all(repeat_stable(p) for p in probes) and any(
        p['difference']['top_token_set_changed'] or p['difference']['first_token_divergence'] is not None
        or p['difference']['maximum_common_logprob_difference'] > 1e-6 for p in probes)
    write_json(folder/'ADAPTER_EFFECT.json', {'status': 'PASS' if passed else 'FAIL',
        'purpose': 'unscored adapter activation acceptance; no ARC query labels', 'probes': probes})
    if not passed:
        raise ValueError('checkpoint74 has no observed effect on served logits')


def check_bundle(bundle):
    for line in (bundle/'SHA256SUMS').read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = (bundle/name.lstrip('*')).resolve()
        if not path.is_relative_to(bundle.resolve()) or digest(path) != expected:
            raise ValueError('frozen bundle checksum mismatch')
    return validate_evaluation_source(bundle/'harness')


def models():
    with urllib.request.urlopen('http://127.0.0.1:18081/v1/models', timeout=3) as response:
        return json.load(response)


def summarize_usage(capture_root):
    usage = [read_json(p).get('usage') or {} for p in capture_root.glob('*/usage.json')]
    usage = [row for row in usage if row]
    summary = {key: sum(row.get(key, 0) or 0 for row in usage)
               for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
    detailed = [(row.get('completion_tokens_details') or {}).get('reasoning_tokens') for row in usage]
    summary['requests_with_usage'] = len(usage)
    summary['requests_with_reasoning_usage'] = sum(value is not None for value in detailed)
    summary['reasoning_tokens'] = sum(detailed) if detailed and all(v is not None for v in detailed) else None
    summary['answer_and_tool_tokens'] = (summary['completion_tokens']-summary['reasoning_tokens']
                                        if summary['reasoning_tokens'] is not None else None)
    return summary


def server_command(name, model, adapter=None):
    if adapter is not None and model != BASE:
        raise ValueError('checkpoint74 may only be applied to the original base model')
    command = ['sudo', 'docker', 'run', '-d', '--name', name, '--label', 'arc2.owner='+name,
        '--gpus', 'all', '--ipc=host', '--network', 'host', '-e', 'HF_HUB_OFFLINE=1',
        '-v', str(model)+':/models/current:ro', '-v', '/var/cache/arc-qwen38-vllm:/root/.cache/vllm',
        IMAGE, '--model', '/models/current', '--served-model-name', 'qwen38-nvfp4',
        '--host', '127.0.0.1', '--port', '18081', '--max-model-len', '262144',
        '--quantization', 'compressed-tensors', '--kv-cache-memory-bytes', '42949672960',
        '--enable-prefix-caching', '--max-num-batched-tokens', '32768', '--max-num-seqs', '15',
        '--speculative-config', '{"method":"mtp","num_speculative_tokens":2}',
        '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_xml', '--reasoning-parser', 'qwen3',
        '--generation-config', 'vllm', '--override-generation-config', json.dumps(POLICY['sampling'])]
    if adapter is not None:
        image_index = command.index(IMAGE)
        command[image_index:image_index] = ['-v', str(adapter)+':/models/checkpoint74:ro']
        command += ['--enable-lora', '--max-lora-rank', '32', '--max-loras', '1',
                    '--lora-modules', 'checkpoint74=/models/checkpoint74']
    return command


def stop_container(name, folder):
    inspect = subprocess.run(['sudo', 'docker', 'inspect', name], capture_output=True, text=True)
    if inspect.returncode:
        return
    identity = json.loads(inspect.stdout)[0]
    if identity['Config']['Labels'].get('arc2.owner') != name:
        raise RuntimeError('refusing to stop a container with different ownership')
    with (folder/'server.log').open('w') as log:
        subprocess.run(['sudo', 'docker', 'logs', name], stdout=log, stderr=subprocess.STDOUT)
    subprocess.run(['sudo', 'docker', 'stop', '-t', '10', name], check=True, capture_output=True, timeout=20)
    subprocess.run(['sudo', 'docker', 'rm', name], check=True, capture_output=True, timeout=10)


def harness(folder, bundle, panel, gold, model_id, seconds, concurrency, seed, *, system_date,
            inline_training_boards=False, presentation_reference=None, second_answer_phase=False):
    folder.mkdir()
    write_json(folder/'challenges.json', panel)
    write_json(folder/'empty.json', {})
    source, rlvr = bundle/'harness', bundle/'rlvr'
    env = environment(source, seed)
    env['ARC2_EVAL_SYSTEM_DATE'] = system_date
    proxy = runner = None
    started = time.monotonic()
    try:
        proxy_cmd = [str(PYTHON), str(rlvr/'rlvr_eval_capture.py'), '--listen-host', '127.0.0.1',
            '--listen-port', '18420', '--upstream-host', '127.0.0.1', '--upstream-port', '18081',
            '--capture-root', str(folder/'capture'), '--include-usage', '--client-model-id', 'qwen38-nvfp4',
            '--upstream-model-id', model_id]
        with (folder/'proxy.log').open('w') as log:
            proxy = subprocess.Popen(proxy_cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(30):
            if proxy.poll() is not None:
                raise RuntimeError('capture proxy failed before evaluation')
            try:
                with urllib.request.urlopen('http://127.0.0.1:18420/v1/models', timeout=2) as response:
                    response.read()
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError('capture proxy readiness')
        seconds -= time.monotonic()-started
        cmd = evaluation_command(folder, source, rlvr/'rlvr_harness_native_entry.py', PYTHON,
                                 port=18420, seconds=seconds, concurrency=concurrency,
                                 inline_training_boards=inline_training_boards,
                                 second_answer_phase=second_answer_phase)
        write_json(folder/'COMMAND.json', cmd)
        with (folder/'runner.log').open('w') as log:
            runner = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic()+seconds
        next_audit = 0.0
        while runner.poll() is None:
            record_path = folder/'records.json'
            records = read_json(record_path).get('records', []) if record_path.exists() else []
            submission = read_json(folder/'submission.json') if (folder/'submission.json').exists() else {}
            score = score_submission(panel, gold, submission)
            score.update(completed_coverage(panel, records))
            write_json(folder/'SCORE.json', score)
            # Actual worker failures fail the experiment promptly. A deadline
            # skip or unsuccessful hypothesis remains a scored zero instead.
            audit_evaluation_records(panel, records, inline_training_boards=inline_training_boards)
            if second_answer_phase:
                from rlvr_second_answer_audit import audit_records
                write_json(folder/'SECOND_ANSWER_INTEGRITY.json', audit_records(
                    folder, panel, records, inline=inline_training_boards))
            if time.monotonic() >= next_audit:
                live_capture = audit_evaluation_capture(folder/'capture')
                if live_capture['model_ids']:
                    require_model_route(live_capture, model_id)
                write_json(folder/'TOOL_INTEGRITY.json', live_capture)
                if second_answer_phase:
                    from rlvr_second_answer_audit import audit_presentation
                    write_json(folder/'PRESENTATION_INTEGRITY.json', audit_presentation(
                        folder, panel, presentation_reference))
                    launch_receipt=folder/'LAUNCH_VERIFIED.json'
                    requests=list((folder/'capture').glob('*/forwarded_request.body'))
                    if (not launch_receipt.exists() and requests and live_capture['complete_model_requests']
                            and live_capture['native_tools']['parsed_tool_calls']
                            and time.time()-max(p.stat().st_mtime for p in requests)<90):
                        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used',
                            '--format=csv,noheader,nounits'],text=True).strip()
                        if int(gpu.split(',')[0])>0:
                            write_json(launch_receipt,{'observed_unix':time.time(),'gpu_utilization_memory':gpu,
                                'request_files':len(requests),'complete_model_requests':live_capture['complete_model_requests'],
                                'native_tool_calls':live_capture['native_tools']['parsed_tool_calls'],
                                'model_route':model_id,'capture_valid':True})
                elif presentation_reference is not None:
                    from rlvr_prompt_presentation import audit_presentation_capture
                    write_json(folder/'PRESENTATION_INTEGRITY.json', audit_presentation_capture(
                        folder/'capture', panel, presentation_reference['prompts'], inline=inline_training_boards,
                        control_users=presentation_reference.get('control_users')))
                next_audit = time.monotonic()+45
            write_json(folder/'STATUS.json', {'phase': 'evaluating', 'elapsed_seconds': time.monotonic()-started,
                                              'score': score})
            if time.monotonic() >= deadline:
                raise TimeoutError('harness failed to finalize inside its recorded arm clock')
            time.sleep(3)
        if runner.returncode:
            raise RuntimeError('harness exited '+str(runner.returncode))
        runner = None
        records = read_json(folder/'records.json')['records']
        execution = audit_evaluation_records(panel, records, inline_training_boards=inline_training_boards)
        if second_answer_phase:
            from rlvr_second_answer_audit import audit_records, audit_presentation
            execution['answer_phases'] = audit_records(
                folder, panel, records, inline=inline_training_boards, final=True)
            write_json(folder/'SECOND_ANSWER_INTEGRITY.json', execution['answer_phases'])
            write_json(folder/'PRESENTATION_INTEGRITY.json', audit_presentation(
                folder, panel, presentation_reference, final=True, records=records))
        elif presentation_reference is not None:
            from rlvr_prompt_presentation import audit_presentation_capture
            presentation = audit_presentation_capture(folder/'capture', panel, presentation_reference['prompts'],
                inline=inline_training_boards, control_users=presentation_reference.get('control_users'))
            if set(presentation['task_ids']) != set(panel):
                raise ValueError('not every task has a captured and verified presentation')
            write_json(folder/'PRESENTATION_INTEGRITY.json', presentation)
        capture = audit_evaluation_capture(folder/'capture')
        require_model_route(capture, model_id)
        if not capture['complete_model_requests'] or not capture['native_tools']['parsed_tool_calls']:
            raise RuntimeError('no completed model requests or parsed native tools')
        write_json(folder/'EXECUTION_INTEGRITY.json', execution)
        write_json(folder/'TOOL_INTEGRITY.json', capture)
        score = score_submission(panel, gold, read_json(folder/'submission.json'))
        score.update(execution['coverage'])
        score['tokens'] = summarize_usage(folder/'capture')
        if second_answer_phase:
            from rlvr_second_answer_audit import score_phases
            score['answer_phases'] = score_phases(panel, gold, records, score_submission)
            score['incremental_second_slot_solves'] = (
                score['correct_top2'] - score['answer_phases']['first_preserved_score']['correct_top2'])
        write_json(folder/'SCORE.json', score)
        write_json(folder/'STATUS.json', {'phase': 'completed', 'observed_unix': time.time()})
        return score, execution, capture
    except BaseException as error:
        write_json(folder/'STATUS.json', {'phase': 'failed', 'error': repr(error), 'observed_unix': time.time()})
        raise
    finally:
        stop_owned(runner)
        stop_owned(proxy)


def main():
    def terminated(signum, frame):
        raise KeyboardInterrupt('supervisor requested termination')
    signal.signal(signal.SIGTERM, terminated)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mode', choices=('canary', 'comparison'), required=True)
    parser.add_argument('--seconds', type=int, default=3600)
    parser.add_argument('--seed', type=int, default=2026092301)
    parser.add_argument('--comparison', choices=('thinkingcap', 'checkpoint74'), default='thinkingcap')
    parser.add_argument('--serving-adapter', type=Path)
    parser.add_argument('--serving-adapter-sha256')
    args = parser.parse_args()
    if args.mode == 'canary' and args.comparison != 'thinkingcap':
        parser.error('checkpoint comparison uses its own per-arm native gates')
    if args.comparison == 'checkpoint74' and (not args.serving_adapter or not args.serving_adapter_sha256):
        parser.error('checkpoint74 requires a verified conditional-model namespace export')
    if args.comparison != 'checkpoint74' and (args.serving_adapter or args.serving_adapter_sha256):
        parser.error('a checkpoint adapter may not be attached to ThinkingCap')
    args.output.mkdir(exist_ok=False)
    started = time.time()
    system_date = datetime.fromtimestamp(started, timezone.utc).date().isoformat()
    try:
        source_receipt = check_bundle(args.bundle)
        if digest(DATA/'MANIFEST.json') != DATASET_SHA:
            raise ValueError('dataset manifest differs from the requested holdout30 policy')
        manifest, panel, gold = validate_development(DATA)
        panel = dict(sorted(panel.items(), key=lambda item: (-len(item[1]['test']), item[0])))
        checkpoint = checkpoint_identity() if args.comparison == 'checkpoint74' else None
        serving_adapter = (serving_adapter_identity(args.serving_adapter, args.serving_adapter_sha256, checkpoint)
                           if checkpoint else None)
        candidate_arm = 'trained' if checkpoint else 'thinkingcap'
        arm_specs = ([('trained', BASE, 'checkpoint74'), ('base', BASE, 'qwen38-nvfp4')]
                     if checkpoint else [('base', BASE, 'qwen38-nvfp4'), ('thinkingcap', CANDIDATE, 'qwen38-nvfp4')])
        plan = {'mode': args.mode, 'comparison': args.comparison, 'dataset_path': str(DATA), 'dataset_sha256': DATASET_SHA,
                'panel': 'public holdout30', 'task_order': list(panel), 'query_count': sum(len(t['test']) for t in panel.values()),
                'policy': POLICY, 'source': source_receipt, 'image': IMAGE, 'tool_parser': 'qwen3_xml',
                'seed': args.seed, 'concurrency': 15, 'maximum_seconds_per_arm': args.seconds,
                'evaluation_is_holdout30': True, 'arms': [arm for arm, _, _ in arm_specs],
                'source_by_task': {k: manifest['source_by_task'][k] for k in panel},
                'clock': 'separate server startup, evaluation and cleanup all charged to each arm',
                'base_model': str(BASE), 'candidate_model': str(BASE if checkpoint else CANDIDATE),
                'adapter': checkpoint, 'lora_enabled_in_both_arms': bool(checkpoint),
                'serving_adapter': serving_adapter,
                'system_prompt_date_iso': system_date,
                'system_prompt_date_scope': 'Fixed once at experiment start for both arms, native gates and all requests; original request bytes retained.',
                'arm_model_routes': {arm: route for arm, _, route in arm_specs}}
        if args.mode == 'canary':
            task = read_json(DATA/'actor/train_challenges.json')[CANARY_TASK]
            assert CANARY_TASK not in set(manifest['heldout_ids'])
            assert manifest['source_by_task'][CANARY_TASK] == 'official_training'
            target = read_json(DATA/'grader/train_solutions.json')[CANARY_TASK]
            plan.update(panel='one official-training solver-delivery sanity case', task_order=[CANARY_TASK],
                        query_count=len(task['test']), concurrency=1)
            write_json(args.output/'PLAN.json', plan)
            assert any(x['id'] == 'thinkingcap-qwen38-27b' for x in models()['data'])
            score, execution, capture = harness(args.output/'canary', args.bundle, {CANARY_TASK: task},
                {CANARY_TASK: target}, 'thinkingcap-qwen38-27b', min(args.seconds, 300), 1, args.seed,
                system_date=system_date)
            if not score['solver_written_outputs'] or not score['training_verified_outputs']:
                raise RuntimeError('model did not write and training-verify a solver in the native harness')
            result = {'status': 'PASS', 'purpose': 'native solver acceptance only, not efficacy',
                      'score': score, 'execution': execution, 'capture': capture}
        else:
            if not 60 <= args.seconds <= 3600:
                raise ValueError('matched run requires at most one hour per arm')
            acceptance = read_json(Path('/lambda/nfs/east-3/arc2026-drm/runs/arc2_thinkingcap_acceptance_r51_20260923/solver_explicit/RESULT.json'))
            if acceptance.get('status') != 'PASS':
                raise ValueError('native solver acceptance has not passed')
            if acceptance['plan']['policy'] != POLICY:
                raise ValueError('effective policy differs from native acceptance')
            # Every arm also exercises this exact frozen evaluator below. That
            # catches deployment/host-verifier regressions before the panel.
            canary_task = read_json(DATA/'actor/train_challenges.json')[CANARY_TASK]
            assert CANARY_TASK not in set(manifest['heldout_ids'])
            assert manifest['source_by_task'][CANARY_TASK] == 'official_training'
            canary_gold = read_json(DATA/'grader/train_solutions.json')[CANARY_TASK]
            plan['per_arm_native_gate'] = {'task_id': CANARY_TASK, 'maximum_seconds': 300,
                'charged_inside_arm_clock': True, 'not_in_efficacy_score': True}
            if not checkpoint:
                receipt = read_json(CANDIDATE/'REMOTE_PROVENANCE.json')
                assert receipt['status'] == 'VERIFIED' and receipt['revision'] == 'f0d598e043266b9c935a2fd6316a31c26831778a'
            write_json(args.output/'PLAN.json', plan)
            lock = (SETUP/'gpu.lock').open('a')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            results = {}
            for arm, model, model_id in arm_specs:
                if not gpu_idle():
                    raise RuntimeError('GPU is owned by another workload')
                arm_root = args.output/arm
                arm_root.mkdir()
                name = 'arc2-matched-'+arm+'-'+str(os.getpid())
                arm_started = time.monotonic()
                deadline = arm_started+args.seconds
                write_json(args.output/'STATUS.json', {'phase': 'starting_server', 'arm': arm, 'observed_unix': time.time()})
                command = server_command(name, model, args.serving_adapter if checkpoint else None)
                write_json(arm_root/'SERVER_COMMAND.json', command)
                try:
                    subprocess.run(command, check=True, stdout=(arm_root/'container_id').open('w'))
                    while True:
                        if time.monotonic() >= min(deadline-80, arm_started+900):
                            raise TimeoutError('server startup exceeded its share of the arm clock')
                        state = subprocess.check_output(['sudo','docker','inspect','-f','{{.State.Running}}',name],text=True).strip()
                        if state != 'true':
                            raise RuntimeError('model server exited during startup')
                        try:
                            identity = models()
                            ids = {x['id'] for x in identity['data']}
                            if not {'qwen38-nvfp4', model_id} <= ids:
                                raise ValueError('server did not advertise the required model/adapter')
                            write_json(arm_root/'MODELS.json', identity)
                            break
                        except OSError:
                            time.sleep(2)
                    write_json(args.output/'STATUS.json', {'phase': 'native_solver_gate', 'arm': arm, 'observed_unix': time.time()})
                    if checkpoint:
                        if checkpoint_identity() != checkpoint:
                            raise ValueError('checkpoint changed before acceptance')
                        if serving_adapter_identity(args.serving_adapter, args.serving_adapter_sha256, checkpoint) != serving_adapter:
                            raise ValueError('serving export changed before acceptance')
                        adapter_effect_gate(arm_root)
                        write_json(arm_root/'CHECKPOINT_IDENTITY.json', checkpoint)
                    gate_score, gate_execution, gate_capture = harness(arm_root/'acceptance', args.bundle,
                        {CANARY_TASK: canary_task}, {CANARY_TASK: canary_gold}, model_id,
                        min(300, deadline-time.monotonic()-80), 1, args.seed, system_date=system_date)
                    if not gate_score['solver_written_outputs'] or not gate_score['training_verified_outputs']:
                        raise RuntimeError('arm failed native solver-writing/training-verification gate')
                    write_json(arm_root/'ACCEPTANCE.json', {'status': 'PASS', 'score': gate_score,
                        'execution': gate_execution, 'capture': gate_capture})
                    write_json(args.output/'STATUS.json', {'phase': 'evaluating', 'arm': arm, 'observed_unix': time.time()})
                    score, execution, capture = harness(arm_root/'eval', args.bundle, panel, gold, model_id,
                        deadline-time.monotonic()-20, 15, args.seed, system_date=system_date)
                finally:
                    stop_container(name, arm_root)
                if checkpoint and (checkpoint_identity() != checkpoint or
                        serving_adapter_identity(args.serving_adapter, args.serving_adapter_sha256, checkpoint) != serving_adapter):
                    raise ValueError('checkpoint adapter/optimizer/export changed during evaluation')
                charged = time.monotonic()-arm_started
                if charged > args.seconds+1:
                    raise RuntimeError('arm exceeded its charged startup-through-cleanup clock')
                score.update(charged_seconds=charged, correct_outputs_per_hour=score['correct_top2']*3600/charged)
                write_json(arm_root/'SCORE.json', score)
                results[arm] = {'score': score, 'execution': execution, 'capture': capture}
            for task in set(results['base']['execution']['task_prompt_sha256']) & set(results[candidate_arm]['execution']['task_prompt_sha256']):
                if results['base']['execution']['task_prompt_sha256'][task] != results[candidate_arm]['execution']['task_prompt_sha256'][task]:
                    raise ValueError('paired effective task prompts differ: '+task)
            for key in ('system_prompt_sha256', 'tool_schema_sha256'):
                if results['base']['capture'][key] != results[candidate_arm]['capture'][key]:
                    raise ValueError('paired effective prompt/tool contract differs: '+key)
            base_hits = {(r['task_id'],r['test_index']) for r in results['base']['score']['rows'] if r['top2']}
            candidate_hits = {(r['task_id'],r['test_index']) for r in results[candidate_arm]['score']['rows'] if r['top2']}
            result = {'status': 'complete', 'arms': results, 'gained': sorted(candidate_hits-base_hits),
                      'lost': sorted(base_hits-candidate_hits), 'shared': sorted(base_hits&candidate_hits)}
        write_json(args.output/'RESULT.json', {**result, 'plan': plan, 'total_wall_seconds': time.time()-started})
        write_json(args.output/'STATUS.json', {'phase': 'completed', 'observed_unix': time.time()})
    except BaseException as error:
        write_json(args.output/'STATUS.json', {'phase': 'failed', 'error': repr(error), 'observed_unix': time.time()})
        raise
    finally:
        write_json(args.output/'TERMINAL.json', {'finished_unix': time.time()})


if __name__ == '__main__':
    main()
