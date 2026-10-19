#!/usr/bin/env python3
"""Fresh matched evaluation only after R71 fully accepts eight cumulative updates."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

import run_arc2_model_comparison_20260923 as comparison
import run_arc2_fresh_rl_resume_20260924 as pilot
import run_arc2_fresh_rl_eight_update_pilot_20260924 as continuation
from rlvr_core import DATA, SETUP, digest, read_json, validate_data, validate_development, write_json
from rlvr_eval_policy import POLICY, audit_evaluation_capture
from rlvr_fresh_policy import DATA_SHA, task_reference, verify_manifest
from rlvr_training_diagnostics import group_diagnostics, summarize_groups
from rlvr_serving import adapter_effect_gate, prepare_serving_adapter

PARENT = SETUP.parent/'arc2_fresh_rl_r71_20260924'
PARENT_SHA = 'f185ab6b691ac041182af8bd40bdbd78fc17defff592fd3b5efc521c1b0f4acd'
PARENT_SERVICE = 'arc2-fresh-rl-r71-20260924.service'
BASE_ROUTE, TRAINED_ROUTE = 'qwen38-nvfp4', 'fresh-rl-eight'
ARM_ROUTES = {'trained':TRAINED_ROUTE, 'base':BASE_ROUTE}


def service_state():
    value=subprocess.check_output(['systemctl','--user','show',PARENT_SERVICE,
        '-p','ActiveState','-p','ExecMainStatus','-p','MainPID'],text=True,timeout=10)
    return dict(line.split('=',1) for line in value.splitlines())


def parent_ready(state, service):
    if state.get('phase')=='failed' or service.get('ActiveState')=='failed':
        raise RuntimeError('R71 failed; no eight-update evaluation is admitted')
    if service.get('ActiveState')=='inactive':
        if (state.get('phase')!='completed' or state.get('completed_updates')!=8
                or service.get('ExecMainStatus')!='0' or service.get('MainPID')!='0'):
            raise RuntimeError('R71 stopped without eight accepted updates and terminal cleanup')
        return True
    return False


def wait_parent(work, maximum=32400):
    began=time.monotonic()
    while True:
        state=read_json(PARENT/'work/acceptance/STATUS.json');service=service_state()
        ready=parent_ready(state,service)
        write_json(work/'QUEUE_STATUS.json',{'phase':'parent_complete' if ready else 'waiting_for_r71',
            'parent_status':state,'service':service,'observed_unix':time.time(),
            'gpu_job_started':False,'required_accepted_updates':8,
            'maximum_queue_seconds':maximum,'optimizer_updates_permitted':0})
        if ready:return
        if time.monotonic()-began>maximum:raise TimeoutError('bounded R71 wait expired')
        time.sleep(10)


argument=continuation.argument


def require_plan(plan, first):
    expected={'mode':'fresh_pilot','initial_updates':4,'target_updates':8,
        'maximum_pilot_updates_before_matched_holdout':8,'max_groups_per_update':4,
        'seconds_per_group':600,'siblings':4,'bundle_sha256':PARENT_SHA,
        'training_sampling':pilot.SAMPLING,'dataset_manifest_sha256':DATA_SHA,
        'kernel_profile':'torch_segmented','gradient_window':65536,'update_watchdog_seconds':7200,
        'parent_run':str(continuation.PARENT),'parent_bundle_sha256':continuation.PARENT_SHA,
        'parent_result_sha256':first['parent_result_sha256'],
        'initial_adapter_sha256':digest(first['adapter']/'adapter_model.safetensors'),
        'initial_optimizer_sha256':digest(first['optimizer']),
        'initial_next_group_sha256':digest(first['pending']),
        'selection':first['policy'],'seed':first['seed'],'evaluation_cadence':continuation.CADENCE}
    if any(plan.get(k)!=v for k,v in expected.items()):
        raise ValueError('R71 changed its accepted ancestor, optimizer, cadence or bounded contract')


def require_summary(result, plan, updates):
    if (result.get('status')!='PASS' or result.get('completed_updates')!=8
            or result.get('new_updates')!=4 or result.get('plan')!=plan or result.get('updates')!=updates
            or [r.get('optimizer_updates') for r in updates]!=[5,6,7,8]
            or any(result.get(k) is not True for k in ('positive_served_effect',
                'new_adapter_used_for_next_generation','matched_holdout_evaluation_required'))):
        raise ValueError('R71 lacks four complete new loops and eight cumulative accepted updates')


def require_optimizer_continuity(old_path, new_path, number, adapter_sha):
    import torch
    torch.set_num_threads(2)
    old=torch.load(old_path,map_location='cpu',weights_only=False)
    new=torch.load(new_path,map_location='cpu',weights_only=False)
    if (old.get('updates')!=number-1 or new.get('updates')!=number
            or old.get('parameter_names')!=new.get('parameter_names')
            or new.get('adapter_sha256')!=adapter_sha):
        raise ValueError('optimizer identity, parameter order or update counter changed')
    a,b=old['optimizer'],new['optimizer']
    if a['param_groups']!=b['param_groups'] or a['state'].keys()!=b['state'].keys() or len(a['state'])!=992:
        raise ValueError('optimizer parameter groups or saved states changed')
    def finite(value):
        if isinstance(value,torch.Tensor):
            if not bool(torch.isfinite(value).all()):raise ValueError('nonfinite optimizer tensor')
        elif isinstance(value,dict):
            for item in value.values():finite(item)
        elif isinstance(value,(list,tuple)):
            for item in value:finite(item)
        elif isinstance(value,float) and not math.isfinite(value):
            raise ValueError('nonfinite optimizer value')
    finite(a);finite(b)
    for key in a['state']:
        if (a['state'][key].keys()!=b['state'][key].keys()
                or float(a['state'][key]['step'])!=number-1
                or float(b['state'][key]['step'])!=number):
            raise ValueError('optimizer step is not a single continuous increment')


def require_export(adapter, serving_path):
    import torch
    from safetensors import safe_open
    identity=read_json(serving_path)['serving_adapter_identity']
    export=Path(identity['serving_adapter']);receipt=read_json(export/'EXPORT_RECEIPT.json')
    if digest(adapter/'adapter_config.json')!=digest(export/'adapter_config.json'):
        raise ValueError('serving export changed adapter configuration')
    with safe_open(adapter/'adapter_model.safetensors',framework='pt',device='cpu') as src, \
         safe_open(export/'adapter_model.safetensors',framework='pt',device='cpu') as dst:
        mapping=receipt['tensor_mapping']
        if (len(src.keys())!=992 or len(dst.keys())!=992 or len(mapping)!=992
                or set(a for a,b in mapping)!=set(src.keys())
                or set(b for a,b in mapping)!=set(dst.keys())):
            raise ValueError('serving namespace mapping is incomplete')
        for source,target in mapping:
            a,b=src.get_tensor(source),dst.get_tensor(target)
            if (a.dtype!=torch.float32 or b.dtype!=torch.float32 or a.shape!=b.shape
                    or not bool(torch.isfinite(a).all()) or not torch.equal(a.view(torch.uint8),b.view(torch.uint8))):
                raise ValueError('serving export is not finite and bitwise equal')
    return export


def admit_parent(tasks):
    verify_manifest(PARENT/'bundle',PARENT_SHA);root=PARENT/'work/acceptance'
    state=read_json(root/'STATUS.json')
    if not parent_ready(state,service_state()):raise ValueError('R71 eight-update acceptance is pending')
    if read_json(root/'TERMINAL.json').get('finished_unix',0)<state.get('observed_unix',0):
        raise ValueError('R71 terminal cleanup is incomplete')
    result,plan,updates=(read_json(root/n) for n in ('RESULT.json','PLAN.json','UPDATES.json'))
    require_summary(result,plan,updates)
    first=continuation.admit_parent(tasks)  # Complete R70, assessed R69 and all earlier accepted lineage.
    require_plan(plan,first)
    if (read_json(root/'CURRICULUM.json')!=first['curriculum']
            or read_json(root/'PRESENTATION_REFERENCE.json')!=first['template']):
        raise ValueError('R71 curriculum or presentation changed')
    adapter,optimizer,pending,index=(first[k] for k in ('adapter','optimizer','pending','index'))
    inherited=pending;gold=read_json(DATA/'grader/train_solutions.json')
    metadata={row['task_id']:row for row in first['curriculum']['rows']}
    serving=continuation.recovery.require_effect(continuation.PARENT/'work/acceptance/updated_serving_004',
        adapter,digest(adapter/'adapter_model.safetensors'))
    diagnostics=[];group_paths=[];files=[PARENT/'bundle/SHA256SUMS',
        continuation.PARENT/'bundle/SHA256SUMS',continuation.PARENT/'work/acceptance/RESULT.json']
    for number,row in zip(range(5,9),updates,strict=True):
        update=root/f'update_{number:03d}';command_path=root/f'update_{number:03d}.command.json'
        command=read_json(command_path)
        for flag,path in [('--adapter',adapter),('--optimizer',optimizer),('--output',update)]:
            continuation.checked_path(argument(command,flag),path)
        if (argument(command,'--max-sequence-tokens')!='65536' or argument(command,'--kernel-profile')!='torch_segmented'
                or argument(command,'--lr')!='2e-6' or '--allow-prefix-gradient' in command):
            raise ValueError('updater changed the full-action learning contract')
        for attempt in range(4):
            group=continuation.checked_group(pending,index,adapter,serving,first,tasks,gold)
            group_paths.append(pending);tid=group['identity']['task_id']
            if continuation.pilot.has_learning_signal(group['episodes']):break
            diagnostics.append(group_diagnostics(group,metadata[tid],'skip_low_dense_reward_contrast'))
            if attempt==3:raise ValueError('R71 exceeded the four-group learning bound')
            if serving.parent==continuation.PARENT/'work/acceptance/updated_serving_004':
                # A skipped inherited group requires R71's fresh acceptance before its next group.
                gate=root/'current_canary_004'
                serving=continuation.recovery.require_effect(root/'current_serving_004',adapter,digest(adapter/'adapter_model.safetensors'))
                continuation.recovery.require_native(gate,digest(adapter/'adapter_model.safetensors'))
                continuation.checked_episode(gate,read_json(gate/'EPISODE.json'),serving,tasks)
                files.extend([serving,gate/'ACCEPTANCE.json',gate/'EPISODE.json'])
            index+=1;pending=root/f'group_{index:03d}/GROUP.json'
        continuation.checked_path(argument(command,'--group'),pending)
        actual,preflight=read_json(update/'RESULT.json'),read_json(update/'PREFLIGHT.json')
        continuation.pilot.require_continued_update(actual,preflight,prior_updates=number-1,
            original_sha=digest(adapter/'adapter_model.safetensors'),group_sha=digest(pending))
        expected=continuation.gradient_preflight(group['episodes'],65536)
        audit=read_json(update/'BACKEND_AUDIT.json');selection=audit['gradient_selection']
        progress=read_json(update/'PROGRESS.json');count=len(expected['requests'])
        kernel=actual['training_runtime']['kernel_profile']
        if (any(preflight.get(k)!=v for k,v in expected.items()) or actual.get('backend_audit')!=audit
                or not continuation.backend_audit_usable(audit) or audit.get('tokens')!=expected['rollout_tokens']
                or selection.get('selected_tokens')!=expected['rollout_tokens']
                or selection.get('selected_requests')!=count or selection.get('total_requests')!=count
                or progress.get('phase')!='backpropagation' or progress.get('request')!=count
                or progress.get('requests')!=count or kernel.get('profile')!='torch_segmented'
                or kernel.get('recurrent_state_detached') is not False or 'FP32' not in kernel.get('delta_compute','')):
            raise ValueError('full captured-action replay, numerical gate or connected gradients are incomplete')
        diagnostics.append(group_diagnostics(group,metadata[tid],'update_verified',actual))
        previous_optimizer=optimizer;adapter,optimizer=update/'policy_adapter',update/'optimizer.pt'
        if (row.get('result_sha256')!=digest(update/'RESULT.json')
                or row.get('adapter_sha256')!=actual['adapter_sha256']
                or actual['adapter_sha256']!=digest(adapter/'adapter_model.safetensors')
                or row.get('optimizer_sha256')!=actual['optimizer_sha256']
                or actual['optimizer_sha256']!=digest(optimizer)):
            raise ValueError('R71 updated adapter or optimizer identity changed')
        require_optimizer_continuity(previous_optimizer,optimizer,number,actual['adapter_sha256'])
        serving=continuation.recovery.require_effect(root/f'updated_serving_{number:03d}',adapter,actual['adapter_sha256'])
        export=require_export(adapter,serving)
        gate=root/f'updated_canary_{number:03d}';continuation.recovery.require_native(gate,actual['adapter_sha256'])
        continuation.checked_episode(gate,read_json(gate/'EPISODE.json'),serving,tasks)
        if (row.get('positive_served_effect') is not True or digest(serving)!=row['serving_receipt_sha256']
                or digest(gate/'ACCEPTANCE.json')!=row['canary_acceptance_sha256']):
            raise ValueError('R71 post-update acceptance receipt changed')
        files.extend([command_path,*[update/n for n in ('RESULT.json','PREFLIGHT.json','BACKEND_AUDIT.json','PROGRESS.json')],
            adapter/'adapter_model.safetensors',adapter/'adapter_config.json',optimizer,serving,
            serving.with_name(serving.name.replace('.SERVING.json','.ADAPTER_EFFECT.json')),
            export/'adapter_model.safetensors',export/'EXPORT_RECEIPT.json',gate/'ACCEPTANCE.json',gate/'EPISODE.json'])
        index+=1;pending=root/f'group_{index:03d}/GROUP.json'
        continuation.checked_path(row['next_policy_group'],pending)
        if digest(pending)!=row['next_policy_group_sha256']:raise ValueError('subsequent generation identity changed')
        if number==8:
            group=continuation.checked_group(pending,index,adapter,serving,first,tasks,gold);group_paths.append(pending)
            diagnostics.append(group_diagnostics(group,metadata[group['identity']['task_id']],'next_policy_rollout_verified'))
    if (sorted(root.glob('group_*/GROUP.json'))!=[p for p in group_paths if p!=inherited]
            or sorted(p.name for p in root.glob('update_*.command.json'))!=[f'update_{n:03d}.command.json' for n in range(5,9)]
            or sorted(p.name for p in root.glob('update_*') if p.is_dir())!=[f'update_{n:03d}' for n in range(5,9)]
            or read_json(root/'GROUP_DIAGNOSTICS.json')!=diagnostics
            or read_json(root/'TRAINING_DIAGNOSTICS.json')!=summarize_groups(diagnostics)):
        raise ValueError('R71 groups, optimizer count or retained diagnostics changed')
    for key,path in [('adapter',adapter),('optimizer',optimizer),('next_policy_group',pending)]:
        continuation.checked_path(result[key],path)
    if (result['adapter_sha256']!=digest(adapter/'adapter_model.safetensors')
            or result['optimizer_sha256']!=digest(optimizer) or result['next_policy_group_sha256']!=digest(pending)):
        raise ValueError('R71 final candidate identity changed')
    files.extend(group_paths)
    files.extend(root/n for n in ('RESULT.json','PLAN.json','STATUS.json','TERMINAL.json','UPDATES.json',
        'CURRICULUM.json','PRESENTATION_REFERENCE.json','GROUP_DIAGNOSTICS.json','TRAINING_DIAGNOSTICS.json'))
    identity={'adapter':str(adapter),'adapter_sha256':result['adapter_sha256'],
        'adapter_config_sha256':digest(adapter/'adapter_config.json'),'optimizer':str(optimizer),
        'optimizer_sha256':result['optimizer_sha256'],'completed_updates':8,'parent_run':str(PARENT),
        'parent_result_sha256':digest(root/'RESULT.json'),'parent_bundle_sha256':PARENT_SHA,
        'next_policy_group_sha256':digest(pending),'evidence_sha256':{str(p):digest(p) for p in files},
        'decision':'Evaluate only after all eight updates and their complete subsequent-generation gates. No further optimization.'}
    return identity,first['policy'],first['template']


def candidate_unchanged(identity):
    if identity.get('completed_updates')!=8 or not identity.get('evidence_sha256'):
        raise ValueError('candidate lacks complete eight-update admission')
    adapter=Path(identity['adapter'])
    if (digest(adapter/'adapter_model.safetensors')!=identity['adapter_sha256']
            or digest(adapter/'adapter_config.json')!=identity['adapter_config_sha256']
            or digest(Path(identity['optimizer']))!=identity['optimizer_sha256']
            or any(digest(Path(p))!=h for p,h in identity['evidence_sha256'].items())):
        raise ValueError('accepted eight-update candidate or parent evidence changed')


def server_command(name, adapter):
    command=comparison.server_command(name,comparison.BASE)
    position=command.index(comparison.IMAGE)
    command[position:position]=['-v',str(adapter)+':/models/fresh-adapter:ro']
    return command+['--enable-lora','--max-lora-rank','32','--max-loras','1',
                    '--lora-modules',TRAINED_ROUTE+'=/models/fresh-adapter']


def presentation_reference(template, panel):
    reference={'prompts':{},'control_users':{}}
    for tid,task in panel.items():
        item=task_reference(template,tid,task)
        for key in reference:reference[key].update(item[key])
    return reference


def observed_harness(folder, bundle, panel, gold, route, seconds, concurrency, seed, *, date,
                     template, identity):
    """Keep the accepted harness unchanged; observe real work alongside it."""
    stop=threading.Event();errors=[]
    def observe():
        while not stop.wait(2):
            capture_root=folder/'capture';receipt=folder/'LAUNCH_VERIFIED.json'
            if receipt.exists():return
            if not capture_root.exists():continue
            try:
                capture=audit_evaluation_capture(capture_root)
                paths=list(capture_root.glob('*/forwarded_request.body'))
                if not (paths and capture['complete_model_requests'] and capture['native_tools']['parsed_tool_calls']):
                    continue
                comparison.require_model_route(capture,route)
                activity=[*paths,*capture_root.glob('*/response.body*')]
                if time.time()-max(p.stat().st_mtime for p in activity)>90:continue
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used',
                    '--format=csv,noheader,nounits'],text=True,timeout=10).strip()
                if int(gpu.split(',')[0])<=0:continue
                write_json(receipt,{'observed_unix':time.time(),'capture_valid':True,'model_route':route,
                    'candidate_identity':identity,'request_files':len(paths),
                    'complete_model_requests':capture['complete_model_requests'],
                    'native_tool_calls':capture['native_tools']['parsed_tool_calls'],
                    'gpu_utilization_memory':gpu})
                return
            except (OSError,ValueError,RuntimeError) as error:
                errors.append(repr(error));return
    observer=threading.Thread(target=observe,daemon=True);observer.start()
    try:
        result=comparison.harness(folder,bundle,panel,gold,route,seconds,concurrency,seed,
            system_date=date,presentation_reference=presentation_reference(template,panel))
    finally:
        stop.set();observer.join(timeout=15)
    if observer.is_alive() or errors:raise RuntimeError('live capture observer failed: '+repr(errors))
    if not (folder/'LAUNCH_VERIFIED.json').exists():
        raise ValueError('no verified actual generation and GPU computation')
    return result


def require_pair(arms, panel):
    for arm in arms.values():
        if arm['score']['total_outputs']!=sum(len(t['test']) for t in panel.values()):
            raise ValueError('comparison denominator changed')
    for key in ('task_prompt_sha256',):
        left,right=(arms[a]['execution'][key] for a in ('base','trained'))
        if set(left)!=set(panel) or left!=right:raise ValueError('paired effective task prompts differ')
    for key in ('system_prompt_sha256','tool_schema_sha256'):
        if arms['base']['capture'][key]!=arms['trained']['capture'][key]:
            raise ValueError('paired effective system/tool contract differs: '+key)
    hits=lambda a:{(r['task_id'],r['test_index']) for r in arms[a]['score']['rows'] if r['top2']}
    base,trained=hits('base'),hits('trained')
    return {'gained':sorted(trained-base),'lost':sorted(base-trained),'shared':sorted(base&trained)}


def run_arm(arm, root, bundle, panel, gold, identity, policy, template, seed, status):
    if pilot.fresh.gpu_processes():raise RuntimeError('another workload owns the GPU')
    folder=root/arm;folder.mkdir();started=time.monotonic();deadline=started+3600
    name='arc2-fresh-eight-eval-'+arm+'-'+str(os.getpid());route=ARM_ROUTES[arm]
    try:
        candidate_unchanged(identity)
        export,export_identity=prepare_serving_adapter(folder,'candidate',comparison.BASE,Path(identity['adapter']))
        if export_identity['zero_delta'] or export_identity['original_adapter_sha256']!=identity['adapter_sha256']:
            raise ValueError('evaluation export is not the accepted nonzero adapter')
        write_json(folder/'CANDIDATE_IDENTITY.json',identity);write_json(folder/'SERVING_IDENTITY.json',export_identity)
        command=server_command(name,export);write_json(folder/'SERVER_COMMAND.json',command)
        status('starting_server',arm=arm)
        with (folder/'container_id').open('w') as out:subprocess.run(command,check=True,stdout=out)
        while True:
            if time.monotonic()>min(deadline-80,started+900):raise TimeoutError('evaluation server readiness')
            if subprocess.check_output(['sudo','docker','inspect','-f','{{.State.Running}}',name],text=True).strip()!='true':
                raise RuntimeError('evaluation server exited')
            try:
                models=comparison.models()
                if not {BASE_ROUTE,TRAINED_ROUTE}<={m['id'] for m in models['data']}:
                    raise ValueError('server lacks the declared base and trained routes')
                write_json(folder/'MODELS.json',models);break
            except OSError:time.sleep(2)
        effect=adapter_effect_gate(folder,'candidate',BASE_ROUTE,TRAINED_ROUTE,export_identity)
        write_json(folder/'ADAPTER_EFFECT.json',effect)
        if not effect['activation_demonstrated']:raise ValueError('candidate has no live evaluation-backend effect')
        task=read_json(DATA/'actor/train_challenges.json')[comparison.CANARY_TASK]
        target=read_json(DATA/'grader/train_solutions.json')[comparison.CANARY_TASK]
        status('native_solver_gate',arm=arm)
        gate_score,gate_execution,gate_capture=observed_harness(folder/'acceptance',bundle,
            {comparison.CANARY_TASK:task},{comparison.CANARY_TASK:target},route,
            min(600,deadline-time.monotonic()-80),1,seed,date=policy['system_date'],template=template,identity=identity)
        if not gate_score['solver_written_outputs'] or not gate_score['training_verified_outputs']:
            raise ValueError('native evaluation solver-writing/training-verification gate failed')
        write_json(folder/'ACCEPTANCE.json',{'status':'PASS','score':gate_score,
            'execution':gate_execution,'capture':gate_capture,'scored_efficacy':False})
        status('evaluating',arm=arm)
        score,execution,capture=observed_harness(folder/'eval',bundle,panel,gold,route,
            deadline-time.monotonic()-20,15,seed,date=policy['system_date'],template=template,identity=identity)
    finally:
        comparison.stop_container(name,folder)
    charged=time.monotonic()-started
    if charged>3601:raise RuntimeError('arm exceeded charged startup-through-cleanup hour')
    candidate_unchanged(identity)
    if digest(export/'adapter_model.safetensors')!=export_identity['serving_adapter_sha256']:
        raise ValueError('serving export changed during evaluation')
    score.update(charged_seconds=charged,correct_outputs_per_hour=score['correct_top2']*3600/charged)
    write_json(folder/'SCORE.json',score)
    return {'score':score,'execution':execution,'capture':capture}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--wait-for-parent',action='store_true')
    parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    work=args.output.parent;work.mkdir(parents=True,exist_ok=True);lock=None;started=time.time()
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('terminated')))
    def status(phase,**extra):
        write_json(args.output/'STATUS.json',{'phase':phase,'observed_unix':time.time(),**extra})
    try:
        verify_manifest(args.bundle);source=comparison.check_bundle(args.bundle)
        if digest(DATA/'MANIFEST.json')!=DATA_SHA:raise ValueError('dataset identity changed')
        tasks=validate_data();manifest,panel,gold=validate_development(DATA)
        panel=dict(sorted(panel.items(),key=lambda x:(-len(x[1]['test']),x[0])))
        if len(panel)!=30 or sum(len(t['test']) for t in panel.values())!=50:
            raise ValueError('expected the existing public holdout30 with 50 outputs')
        if comparison.CANARY_TASK in panel or manifest['source_by_task'][comparison.CANARY_TASK]!='official_training':
            raise ValueError('native canary must remain an unscored official-training task')
        if args.preflight_only:
            verify_manifest(PARENT/'bundle',PARENT_SHA)
            first=continuation.admit_parent(tasks)
            require_plan(read_json(PARENT/'work/acceptance/PLAN.json'),first)
            reference=presentation_reference(first['template'],panel)
            write_json(work/'CPU_PREFLIGHT.json',{'status':'PASS_CPU_ONLY_PARENT_PENDING',
                'observed_unix':time.time(),'bundle_sha256':digest(args.bundle/'SHA256SUMS'),
                'dataset_sha256':DATA_SHA,'eligible_tasks':len(tasks),'holdout_tasks':len(panel),
                'holdout_outputs':50,'prompt_references':len(reference['prompts']),
                'verified_inherited_updates':4,'required_accepted_updates':8,
                'parent_status':read_json(PARENT/'work/acceptance/STATUS.json'),
                'gpu_jobs_started':0,'generation_requests':0,'optimizer_operations':0})
            return
        if args.wait_for_parent:wait_parent(work)
        signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('post-queue evaluation watchdog')))
        signal.alarm(8100)
        identity,policy,template=admit_parent(tasks)
        if policy['training_boards']!='external' or policy['second_answer_phase'] is not False:
            raise ValueError('this frozen evaluation requires the selected single external-board phase')
        lock=(SETUP/'gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if pilot.fresh.gpu_processes():raise RuntimeError('another workload owns the GPU; no evaluation dispatch')
        args.output.mkdir(exist_ok=False)
        dispatched=time.time()
        plan={'mode':'comparison','comparison':'fresh_rl_eight','arms':list(ARM_ROUTES),
            'arm_labels':{'base':'Fresh unmodified base','trained':'Fresh RL · 8 updates'},
            'arm_model_routes':ARM_ROUTES,'candidate_identity':identity,'parent_run':str(PARENT),
            'accepted_update_count':8,'evaluation_cadence':continuation.CADENCE,
            'maximum_queue_seconds':32400,'post_queue_watchdog_seconds':8100,
            'parent_result_sha256':identity['parent_result_sha256'],'dataset_path':str(DATA),
            'dataset_sha256':DATA_SHA,'panel':'public holdout30','evaluation_is_holdout30':True,
            'task_order':list(panel),'query_count':50,'policy':POLICY,'source':source,
            'image':comparison.IMAGE,'base_model':str(comparison.BASE),'candidate_model':str(comparison.BASE),
            'evaluation_backend':'NVFP4, vLLM0.29, MTP2, qwen3_xml, 40 GiB KV, 262144 server context',
            'training_backend_difference':'BF16/no MTP/top_p1/top_k-1 for RL; evaluation uses top_p.95/top_k20 identically in both arms.',
            'seed':2026092301,'concurrency':15,'maximum_seconds_per_arm':3600,
            'clock':'Each arm charges separate export/startup/effect/native gate/evaluation/cleanup; fresh base score.',
            'lora_enabled_in_both_arms':True,'reused_control':False,'optimizer_updates_permitted':0,
            'presentation_by_arm':{'base':'external','trained':'external'},
            'second_answer_by_arm':{'base':False,'trained':False},
            'system_prompt_date_iso':policy['system_date'],
            'per_arm_native_gate':{'task_id':comparison.CANARY_TASK,'maximum_seconds':600,
                'charged_inside_arm_clock':True,'not_in_efficacy_score':True},
            'bundle_sha256':digest(args.bundle/'SHA256SUMS'),
            'evidence_limit':'One sequential matched seed on repeatedly used public development holdout30.'}
        write_json(args.output/'PLAN.json',plan)
        write_json(args.output/'DISPATCH_RECEIPT.json',{'observed_unix':time.time(),
            'parent_result_sha256':identity['parent_result_sha256'],'candidate_identity':identity,
            'gpu_free':True,'exclusive_lock':str(SETUP/'gpu.lock')})
        write_json(work/'QUEUE_STATUS.json',{'phase':'dispatched','observed_unix':time.time()})
        arms={}
        for arm in ARM_ROUTES:
            arms[arm]=run_arm(arm,args.output,args.bundle,panel,gold,identity,policy,template,2026092301,status)
        paired=require_pair(arms,panel)
        write_json(args.output/'RESULT.json',{'status':'complete','arms':arms,**paired,'plan':plan,
            'total_wall_seconds':time.time()-dispatched,'queue_and_cpu_admission_seconds':dispatched-started,
            'charged_arm_seconds':sum(a['score']['charged_seconds'] for a in arms.values()),
            'accuracy_scope':'repeatedly used development holdout30'})
        status('completed')
    except BaseException as error:
        if args.output.exists():status('failed',error=repr(error))
        else:write_json(work/'QUEUE_STATUS.json',{'phase':'failed','error':repr(error),
            'observed_unix':time.time(),'gpu_job_started':False})
        raise
    finally:
        if args.output.exists():write_json(args.output/'TERMINAL.json',{'finished_unix':time.time()})
        if lock:lock.close()
        signal.alarm(0)


if __name__=='__main__':main()

