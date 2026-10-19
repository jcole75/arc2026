#!/usr/bin/env python3
"""One fresh real RL update, followed by verified serving and native generation."""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import urllib.request

from rlvr_core import (DATA, INITIAL, INITIAL_SHA, MODEL, PYTHON, SETUP, controlled_stage_stops,
                       digest, exact_score, load_capture, read_json, validate_data, write_json)
from rlvr_eval_policy import (POLICY, evaluation_command, validate_evaluation_source,
                              audit_evaluation_capture, audit_evaluation_records)
from rlvr_fresh_policy import (CANARY, DATA_SHA, PARENT_SHA, balanced_curriculum,
                              presentation_template, require_update, select_policy,
                              task_reference, verify_manifest)
from rlvr_harness_contract import BASE_MODEL_ID, HARNESS_MODEL_ID
from rlvr_harness_reward import REWARD_V2, has_learning_signal, task_training_metrics, verified_reward
from rlvr_integrity import require_episode_isolation
from rlvr_second_answer_audit import audit_records, audit_presentation
from rlvr_serving import adapter_namespace, start_pinned_server
from rlvr_sampling import training_sampling_profile
from rlvr_training_diagnostics import group_diagnostics, summarize_groups

HERE = Path(__file__).resolve().parent
PARENT = SETUP.parent/'arc2_second_answer_r59_20260924'
PARENT_SERVICE = 'arc2-second-answer-r59-20260924.service'


def environment(source, seed):
    env = dict(os.environ)
    env.update(PATH=f'{SETUP}/venv-lego/bin:/usr/local/bin:/usr/bin:/bin',
        CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1',
        HF_HOME=str(SETUP/'cache/hf'), VLLM_CACHE_ROOT=str(SETUP/'cache/vllm'),
        ARC_OPENCODE_SAMPLING_SEED=str(seed), ARC_RLVR_SOURCE=str(source), ARC_RLVR_SETUP=str(SETUP),
        ARC2_RLVR_DATASET_PATH=str(DATA), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    return env


def spawn(command, folder, name, source, seed=2026092401):
    write_json(folder/(name+'.command.json'),command)
    with (folder/(name+'.log')).open('w') as log:
        return subprocess.Popen(command,cwd=source,env=environment(source,seed),
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)


def stop_owned(process):
    if process is None:
        return
    if hasattr(process,'stop_server'):
        process.stop_server(); return
    if process.poll() is None:
        os.killpg(process.pid,signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL); process.wait(timeout=20)


def wait_ready(process, port, timeout=900):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        if process.poll() is not None:
            raise RuntimeError('owned endpoint exited before acceptance')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=2) as reply:
                if reply.status == 200:
                    reply.read(); return
        except (OSError,ValueError):
            pass
        time.sleep(1)
    raise TimeoutError('owned endpoint readiness deadline expired')


def gpu_processes():
    return subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
        capture_output=True,text=True,check=True,timeout=10).stdout.split()


def wait_parent(output, maximum=4200):
    start = time.monotonic()
    while True:
        state = read_json(PARENT/'work/compare/STATUS.json')
        service = subprocess.run(['systemctl','--user','show',PARENT_SERVICE,
            '-p','ActiveState','-p','ExecMainStatus'],capture_output=True,text=True,check=True,timeout=10)
        properties = dict(line.split('=',1) for line in service.stdout.splitlines())
        if state.get('phase') == 'failed' or properties.get('ActiveState') == 'failed':
            raise RuntimeError('R59 failed; fresh RL policy selection is not admitted')
        ready = state.get('phase') == 'completed' and properties.get('ActiveState') == 'inactive'
        write_json(output/'QUEUE_STATUS.json',{'phase':'parent_complete' if ready else 'waiting_for_r59',
            'parent_status':state, 'service':properties,'observed_unix':time.time(),'gpu_job_started':False})
        if ready:
            if properties.get('ExecMainStatus') != '0':
                raise RuntimeError('parent service did not exit successfully')
            return
        if time.monotonic()-start > maximum:
            raise TimeoutError('bounded predecessor wait expired')
        time.sleep(10)


def parent_policy(tasks):
    verify_manifest(PARENT/'bundle',PARENT_SHA)
    root = PARENT/'work/compare'
    if read_json(root/'STATUS.json').get('phase') != 'completed':
        raise ValueError('parent final comparison checks are not complete')
    result = read_json(root/'RESULT.json')
    policy = select_policy(result)
    if (result['plan'] != read_json(root/'PLAN.json')
            or result['arms']['second']['score'] != read_json(root/'second/SCORE.json')
            or result['arms']['base']['score'] != read_json(root/'REFERENCE_ACCEPTANCE.json')['score']
            or read_json(root/'second/ACCEPTANCE.json').get('status') != 'PASS'):
        raise ValueError('parent accepted evidence changed')
    template = presentation_template(root/'second/acceptance',tasks[CANARY])
    policy.update(parent_result_sha256=digest(root/'RESULT.json'),parent_bundle_sha256=PARENT_SHA)
    return policy,template


def verify_host_sources(folder, tid, task, rows, source, seed):
    phases = ['first']
    if any((r.get('second_answer') or {}).get('attempted') for r in rows):
        phases.append('second')
    receipts = {}
    for phase in phases:
        subprocess.run([str(PYTHON),str(HERE/'rlvr_host_verifier.py'),
            '--episode',str(folder),'--task-id',tid,'--phase',phase],
            env=environment(source,seed),check=True,capture_output=True,timeout=60)
        name = 'HOST_TRAINING_RECEIPT.json' if phase == 'first' else 'HOST_SECOND_TRAINING_RECEIPT.json'
        receipt = read_json(folder/name)
        selected = rows[0] if phase == 'first' else rows[0]['second_answer_record']
        expected = hashlib.sha256((selected.get('solver_source_final') or '').encode()).hexdigest()
        if receipt['source_sha256'] != expected or receipt.get('training_only') is not True:
            raise ValueError('independent host verification source identity mismatch')
        if selected.get('training_ok_final') is True and receipt['metrics']['training_perfect'] is not True:
            raise ValueError('solver claimed a training pass that the independent host did not reproduce')
        receipts[phase] = receipt
    return receipts


def run_episode(folder, tid, task, *, sibling, seed, seconds, source, policy, template):
    folder.mkdir(exist_ok=False)
    write_json(folder/'challenges.json',{tid:task}); write_json(folder/'empty.json',{})
    port, proxy, runner, samples = 18400+sibling, None, None, []
    began = time.monotonic()
    try:
        proxy = spawn([str(PYTHON),str(HERE/'rlvr_policy_capture.py'),
            '--listen-host','127.0.0.1','--listen-port',str(port),'--upstream-host','127.0.0.1',
            '--upstream-port','18081','--capture-root',str(folder/'capture'),'--include-usage'],
            folder,'proxy',source,seed)
        wait_ready(proxy,port,30)
        command = evaluation_command(folder,source,HERE/'rlvr_harness_native_entry.py',PYTHON,
            port=port,seconds=seconds,concurrency=1,model_id=HARNESS_MODEL_ID,
            inline_training_boards=False,second_answer_phase=policy['second_answer_phase'])
        runner = spawn(command,folder,'native',source,seed)
        next_sample = 0
        while runner.poll() is None:
            if time.monotonic()-began > seconds+120:
                raise TimeoutError('native rollout exceeded its finite infrastructure watchdog')
            if time.monotonic() >= next_sample:
                utilization = subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu',
                    '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10)
                captures = list((folder/'capture').glob('*/forwarded_request.body'))
                samples.append({'observed_unix':time.time(),'gpu_utilization':int(utilization.stdout.strip()),
                    'request_files':len(captures),'latest_request_unix':max((p.stat().st_mtime for p in captures),default=None)})
                next_sample = time.monotonic()+10
            time.sleep(1)
        if runner.returncode:
            raise RuntimeError(f'native rollout failed: {runner.returncode}')
        selected = read_json(folder/'submission.json')[tid]
        write_json(folder/'FINALIZER_RECEIPT.json',{'task_id':tid,'selected':selected,
            'submission_sha256':digest(folder/'submission.json'),'frozen_unix':time.time(),
            'seed':seed,'native_exit_code':0})
        time.sleep(2)  # Allow only the owned proxy to finish its final receipt.
        rows = read_json(folder/'records.json')['records']
        panel = {tid:task}
        execution = audit_evaluation_records(panel,rows)
        if execution['coverage']['model_attempted_outputs'] != len(task['test']):
            raise ValueError('rollout has undispatched query outputs')
        if policy['second_answer_phase']:
            phase_audit = audit_records(folder,panel,rows,inline=False,final=True)
            write_json(folder/'SECOND_ANSWER_INTEGRITY.json',phase_audit)
        elif any(r.get('second_answer_record') or (r.get('second_answer') or {}).get('enabled') for r in rows):
            raise ValueError('disabled policy unexpectedly executed a second phase')
        reference = task_reference(template,tid,task)
        if any(r['prompt'] != reference['prompts'][tid] for r in rows):
            raise ValueError('rollout task prompt differs from the chosen effective policy')
        presentation = audit_presentation(folder,panel,reference,final=True,records=rows)
        write_json(folder/'PRESENTATION_INTEGRITY.json',presentation)
        sampling = training_sampling_profile(policy.get('training_sampling_profile','selected'))
        capture = audit_evaluation_capture(folder/'capture',sampling=sampling['parameters'])
        if (capture['model_ids'] != [HARNESS_MODEL_ID]
                or any(capture[key] != template[key] for key in ('system_prompt_sha256','tool_schema_sha256'))):
            raise ValueError('native model route, system prompt, or tool schema changed')
        write_json(folder/'TOOL_INTEGRITY.json',capture)
        write_json(folder/'EXECUTION_INTEGRITY.json',execution)
        require_episode_isolation(rows)
        requests = load_capture(folder/'capture',stops=controlled_stage_stops(folder/'records.json'))
        serving = read_json(Path(os.environ['ARC2_RLVR_SERVING_RECEIPT']))
        sha = serving['serving_adapter_identity']['original_adapter_sha256']
        for request in requests:
            receipt = read_json(Path(request['capture'])/'result.json')['usage_injection']
            if (request['model'] != HARNESS_MODEL_ID or receipt.get('policy_adapter_sha256') != sha
                    or receipt.get('serving_receipt') != str(Path(os.environ['ARC2_RLVR_SERVING_RECEIPT']).resolve())):
                raise ValueError('captured actions are not bound to the accepted current adapter')
        verified = verify_host_sources(folder,tid,task,rows,source,seed)
        metrics = task_training_metrics(rows,tid,task,selected,verified_metrics=verified['first']['metrics'])
        native_tools = sum(r['parsed_tool_calls'] for r in requests)
        if not native_tools or not any(s['gpu_utilization'] > 0 and s['request_files'] for s in samples):
            raise ValueError('native generation and GPU computation were not both observed')
        write_json(folder/'LAUNCH_VERIFIED.json',{'status':'PASS','sampling':sampling,
            'policy_sha256':sha,'captured_requests':len(requests),'native_tools':native_tools,
            'phase_initial_requests':presentation['task_ids_by_phase'],'gpu_samples':samples,
            'serving_receipt_sha256':digest(Path(os.environ['ARC2_RLVR_SERVING_RECEIPT']))})
        episode = {'valid':True,'episode_id':folder.name,'task_id':tid,'seed':seed,'selected':selected,
            'requests':requests,'generated_tokens':sum(len(r['gen_token_ids']) for r in requests),
            'training_metrics':metrics,'host_phase_receipts':verified,
            'protocol_isolation_verified':True,'elapsed_seconds':time.monotonic()-began,
            'finalizer_receipt_sha256':digest(folder/'FINALIZER_RECEIPT.json'),
            'policy_adapter_sha256':sha,'second_answer_phase':policy['second_answer_phase']}
        write_json(folder/'EPISODE.json',episode)
        return episode
    except Exception as error:
        failure = {'valid':False,'episode_id':folder.name,'task_id':tid,'error':repr(error),
                   'elapsed_seconds':time.monotonic()-began,'gpu_samples':samples}
        write_json(folder/'FAILED.json',failure)
        return failure
    finally:
        stop_owned(runner); stop_owned(proxy)


def native_gate(folder, tasks, source, policy, template, seed):
    seconds = policy.get('native_gate_seconds',300)
    if type(seconds) is not int or not 300 <= seconds <= 600:
        raise ValueError('native gate allowance must be between 300 and 600 seconds')
    episode = run_episode(folder,CANARY,tasks[CANARY],sibling=0,seed=seed,seconds=seconds,
                          source=source,policy=policy,template=template)
    expected = {'first','second'} if policy['second_answer_phase'] else {'first'}
    if (not episode['valid'] or set(episode.get('host_phase_receipts',{})) != expected
            or any(not r['metrics']['training_perfect'] for r in episode.get('host_phase_receipts',{}).values())):
        raise RuntimeError('native solver, exact-token, phase and independent training-verification gate failed')
    phases = read_json(folder/'PRESENTATION_INTEGRITY.json')['tokens_by_phase']
    if any(phases[p]['completed_requests'] < 1 or phases[p]['native_tool_calls'] < 1 for p in expected):
        raise RuntimeError('native canary requires completed model requests and parsed tools in every selected phase')
    write_json(folder/'ACCEPTANCE.json',{'status':'PASS','phase_count':len(expected),
        'policy_adapter_sha256':episode['policy_adapter_sha256'],'query_labels_used':False,
        'native_generation_after_serving_effect_gate':True,'scored_efficacy':False})
    return episode


def collect_group(folder, tid, task, adapter, source, policy, template, seed, seconds):
    folder.mkdir()
    identity = {'task_id':tid,'policy_sha256':digest(adapter/'adapter_model.safetensors'),
        'dataset_manifest_sha256':DATA_SHA,'group_size':4,'minimum_valid_siblings':2,
        'episode_seconds':seconds,'seed':seed,'reward_version':REWARD_V2,
        'input_sha256':hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest(),
        'policy':policy,'backend':'BF16 vLLM0.29 without speculative decoding'}
    write_json(folder/'IDENTITY.json',identity)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_episode,folder/f'episode_{i}',tid,task,sibling=i,seed=seed+i,
            seconds=seconds,source=source,policy=policy,template=template) for i in range(4)]
        episodes = [future.result() for future in futures]
    valid = [e for e in episodes if e['valid']]
    # Host labels are read only after every sibling has stopped and frozen its answers.
    gold = read_json(DATA/'grader/train_solutions.json')[tid]
    for episode in valid:
        episode['query_exact_fraction'] = exact_score(episode['selected'],gold)
        components = verified_reward(query_exact_fraction=episode['query_exact_fraction'],
            query_count=len(task['test']),generated_tokens=episode['generated_tokens'],metrics=episode['training_metrics'])
        episode.update(reward_components=components,reward=components['reward'])
    group = {'identity':identity,'valid':len(valid)>=2,'valid_siblings':len(valid),'episodes':episodes}
    write_json(folder/'GROUP.json',group)
    return group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--wait-for-parent',action='store_true')
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--max-groups',type=int,default=4)
    parser.add_argument('--seconds',type=int,default=600)
    parser.add_argument('--seed',type=int,default=2026092401)
    parser.add_argument('--training-sampling-profile',choices=['selected','full_support'],default='selected')
    parser.add_argument('--curriculum-offset',type=int,default=0)
    parser.add_argument('--native-gate-seconds',type=int,default=300)
    args = parser.parse_args()
    if (not 1 <= args.max_groups <= 4 or not 300 <= args.seconds <= 600
            or not 0 <= args.curriculum_offset < 8 or not 300 <= args.native_gate_seconds <= 600):
        raise ValueError('first-update acceptance is bounded to four groups of at most 600 seconds')
    verify_manifest(args.bundle)
    source = args.bundle.resolve()/'harness'
    validate_evaluation_source(source)
    if digest(DATA/'MANIFEST.json') != DATA_SHA or digest(INITIAL/'adapter_model.safetensors') != INITIAL_SHA:
        raise ValueError('dataset or pristine initial adapter changed')
    tasks = validate_data()
    identity = adapter_namespace(MODEL,INITIAL)
    if not identity['zero_delta'] or identity['tensor_count'] != 992:
        raise ValueError('fresh lineage requires the verified all-zero-B initial adapter')
    curriculum = balanced_curriculum(tasks,read_json(DATA/'MANIFEST.json'),args.seed)
    template = presentation_template(PARENT/'work/compare/second/acceptance',tasks[CANARY])
    if args.preflight_only:
        print(json.dumps({'status':'PREPARED_NOT_GPU_ACCEPTED','bundle_sha256':digest(args.bundle/'SHA256SUMS'),
            'pristine_adapter_sha256':INITIAL_SHA,'initial_identity':identity,
            'curriculum_counts':curriculum['available_by_source'],'canary_template':template,
            'training_sampling':training_sampling_profile(args.training_sampling_profile),
            'curriculum_offset':args.curriculum_offset,
            'native_gate_seconds':args.native_gate_seconds,
            'parent_result_still_required':True}))
        return
    args.output.mkdir(exist_ok=False,parents=True)
    server, trainer, lock = None, None, None
    began = time.monotonic()
    def status(phase,**extra):
        write_json(args.output/'STATUS.json',{'phase':phase,'observed_unix':time.time(),
                   'elapsed_seconds':time.monotonic()-began,**extra})
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('terminated')))
    try:
        if args.wait_for_parent:
            status('waiting_for_r59'); wait_parent(args.output)
        policy,template = parent_policy(tasks)
        sampling = training_sampling_profile(args.training_sampling_profile)
        policy['training_sampling_profile'] = sampling['name']
        policy['native_gate_seconds'] = args.native_gate_seconds
        os.environ['ARC2_RLVR_TRAINING_SAMPLING'] = sampling['name']
        os.environ['ARC2_EVAL_SYSTEM_DATE'] = policy['system_date']
        write_json(args.output/'CURRICULUM.json',curriculum)
        write_json(args.output/'PRESENTATION_REFERENCE.json',template)
        plan = {'hypothesis':'A fresh actual on-policy adapter update can be captured, fully replayed and used for next generation.',
            'target_updates':1,'maximum_pilot_updates_before_matched_holdout':8,'max_groups':args.max_groups,
            'post_update_rollout_groups':1,
            'curriculum_offset':args.curriculum_offset,
            'training_sampling':sampling,
            'training_sampling_ablation':('Explicit full-support training avoids numerical hard-cutoff support changes; '
                'this differs from the filtered policy-selection evaluation and requires fresh rollout/replay acceptance.'
                if sampling['name']=='full_support' else None),
            'seconds_per_group':args.seconds,'siblings':4,'seed':args.seed,'policy':POLICY,'selection':policy,
            'dataset_manifest_sha256':DATA_SHA,'bundle_sha256':digest(args.bundle/'SHA256SUMS'),
            'initial_adapter_sha256':INITIAL_SHA,'initial_optimizer':None,'kernel_profile':'torch_segmented',
            'gradient_window':65536,'gradient_policy':'all captured actions, both phases when enabled',
            'training_backend':'BF16 vLLM0.29 qwen3_xml, no speculative decoding; HF BF16 replay acceptance required',
            'evaluation_backend_difference':'Policy selected with NVFP4/MTP; numerical equivalence is not assumed.',
            'reward':REWARD_V2,'weak_shaping':'first-phase independent host metrics',
            'exact_reward':'host-only merged two-slot outputs','token_cost':'all captured actions in both phases',
            'update_watchdog_seconds':7200,'accuracy_improvement_claimed':False}
        write_json(args.output/'PLAN.json',plan)
        lock = (SETUP/'gpu.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if gpu_processes():
            raise RuntimeError('another workload owns the GPU; refusing automatic dispatch')
        write_json(args.output/'DISPATCH_RECEIPT.json',{'observed_unix':time.time(),
            'parent_result_sha256':policy['parent_result_sha256'],'gpu_free':True,'exclusive_lock':str(SETUP/'gpu.lock')})
        adapter = args.output/'initial_adapter'; adapter.mkdir()
        for name in ('adapter_model.safetensors','adapter_config.json'):
            shutil.copy2(INITIAL/name,adapter/name)
        if digest(adapter/'adapter_model.safetensors') != INITIAL_SHA:
            raise ValueError('fresh adapter copy failed identity check')
        def serve(current,folder):
            folder.mkdir()
            owned = start_pinned_server(folder,MODEL,SETUP/'reference-tokenizer',current,
                BASE_MODEL_ID,HARNESS_MODEL_ID,4,spawn,source,wait_ready,profile=sampling['serving_profile'])
            os.environ['ARC2_RLVR_SERVING_RECEIPT'] = str(owned.receipt_path.resolve())
            return owned
        status('pristine_native_acceptance',completed_updates=0)
        server = serve(adapter,args.output/'pristine_serving')
        native_gate(args.output/'pristine_canary',tasks,source,policy,template,args.seed)
        diagnostics, chosen = [], None
        metadata = {row['task_id']:row for row in curriculum['rows']}
        for index in range(args.curriculum_offset,args.curriculum_offset+args.max_groups):
            tid=curriculum['task_order'][index]
            status('collecting_rollouts',group=index,task_id=tid,completed_updates=0)
            folder = args.output/f'group_{index:03d}'
            group = collect_group(folder,tid,tasks[tid],adapter,source,policy,template,args.seed+100*index,args.seconds)
            disposition = ('group_invalid' if not group['valid'] else
                'admitted_for_update' if has_learning_signal(group['episodes']) else 'skip_low_dense_reward_contrast')
            diagnostics.append(group_diagnostics(group,metadata[tid],disposition))
            write_json(args.output/'GROUP_DIAGNOSTICS.json',diagnostics)
            write_json(args.output/'TRAINING_DIAGNOSTICS.json',summarize_groups(diagnostics))
            # Infrastructure failures cannot silently remove costly/long trajectories.
            if any(not e['valid'] for e in group['episodes']):
                raise RuntimeError('invalid native sibling; diagnose before any optimizer update')
            if has_learning_signal(group['episodes']):
                chosen = (folder,group,tid); break
        if chosen is None:
            raise RuntimeError('bounded groups produced no verified quality contrast; no update made')
        stop_owned(server); server = None
        if gpu_processes():
            raise RuntimeError('serving cleanup did not release GPU')
        folder,group,tid = chosen
        update = args.output/'update_001'
        status('full_action_update',completed_updates=0,task_id=tid)
        trainer = spawn([str(PYTHON),str(HERE/'rlvr_harness_adaptation_update.py'),
            '--group',str(folder/'GROUP.json'),'--adapter',str(adapter),'--output',str(update),
            '--lr','2e-6','--max-sequence-tokens','65536','--kernel-profile','torch_segmented'],
            args.output,'trainer',source,args.seed)
        if trainer.wait(timeout=7200):
            raise RuntimeError('fresh update failed; inspect backend and full-gradient receipts')
        result = read_json(update/'RESULT.json'); preflight = read_json(update/'PREFLIGHT.json')
        require_update(result,preflight,original_sha=INITIAL_SHA)
        adapter = update/'policy_adapter'
        if (digest(adapter/'adapter_model.safetensors') != result['adapter_sha256']
                or digest(update/'optimizer.pt') != result['optimizer_sha256']):
            raise ValueError('new adapter/optimizer identity changed')
        diagnostics[-1] = group_diagnostics(group,metadata[tid],'update_verified',result)
        write_json(args.output/'GROUP_DIAGNOSTICS.json',diagnostics)
        write_json(args.output/'TRAINING_DIAGNOSTICS.json',summarize_groups(diagnostics))
        status('updated_policy_native_acceptance',completed_updates=1)
        server = serve(adapter,args.output/'updated_serving')
        served = read_json(server.receipt_path)
        if served['adapter_effect'].get('activation_demonstrated') is not True:
            raise ValueError('updated nonzero adapter has no proven served effect')
        next_episode = native_gate(args.output/'updated_canary',tasks,source,policy,template,args.seed+10000)
        if next_episode['policy_adapter_sha256'] != result['adapter_sha256']:
            raise ValueError('next native generation did not use the newly updated adapter')
        # Exercise the next actual four-sibling RL round as well as the canary.
        # Preserve it for update 2, but do not perform another update here.
        next_tid = curriculum['task_order'][index+1]
        next_folder = args.output/'next_policy_group'
        status('updated_policy_rollouts',completed_updates=1,task_id=next_tid)
        next_group = collect_group(next_folder,next_tid,tasks[next_tid],adapter,source,policy,template,
                                   args.seed+100*(index+1),args.seconds)
        next_valid = (all(e.get('valid') and e.get('policy_adapter_sha256') == result['adapter_sha256']
                          for e in next_group['episodes']) and len(next_group['episodes']) == 4)
        diagnostics.append(group_diagnostics(next_group,metadata[next_tid],
            'next_policy_rollout_verified' if next_valid else 'group_invalid'))
        write_json(args.output/'GROUP_DIAGNOSTICS.json',diagnostics)
        write_json(args.output/'TRAINING_DIAGNOSTICS.json',summarize_groups(diagnostics))
        if not next_valid:
            raise ValueError('next actual RL round was not completely captured from the updated adapter')
        stop_owned(server); server = None
        write_json(args.output/'RESULT.json',{'status':'PASS','completed_updates':1,'plan':plan,
            'adapter_sha256':result['adapter_sha256'],'optimizer_sha256':result['optimizer_sha256'],
            'update_result_sha256':digest(update/'RESULT.json'),'updated_serving_receipt':served,
            'next_generation_episode_sha256':digest(args.output/'updated_canary/EPISODE.json'),
            'next_policy_group':str(next_folder/'GROUP.json'),
            'next_policy_group_sha256':digest(next_folder/'GROUP.json'),
            'full_gradient_coverage':True,'backend_audit_passed':True,'positive_served_effect':True,
            'new_adapter_used_for_next_generation':True,'accuracy_improvement_claimed':False,
            'elapsed_seconds':time.monotonic()-began})
        status('completed',completed_updates=1)
    except BaseException as error:
        status('failed',error=repr(error)); raise
    finally:
        stop_owned(trainer); stop_owned(server)
        write_json(args.output/'TERMINAL.json',{'finished_unix':time.time()})
        if lock:
            lock.close()


if __name__ == '__main__':
    main()
