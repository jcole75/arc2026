#!/usr/bin/env python3
"""Fresh matched evaluation of two accepted updates after the bounded no-signal stop."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

import run_arc2_model_comparison_20260923 as comparison
import run_arc2_fresh_rl_resume_20260924 as pilot
from rlvr_core import DATA, SETUP, digest, read_json, validate_data, validate_development, write_json
from rlvr_eval_policy import POLICY, audit_evaluation_capture
from rlvr_fresh_policy import DATA_SHA, task_reference, verify_manifest
from rlvr_serving import adapter_effect_gate, prepare_serving_adapter
from rlvr_training_diagnostics import group_diagnostics

PARENT = SETUP.parent/'arc2_fresh_rl_r67_20260924'
PARENT_SHA = '7ef008661824d0330cf5d0f92281fdcca7d678a5b1c4039b103eeb77cecb3660'
PARENT_SERVICE = 'arc2-fresh-rl-r67-20260924.service'
BASE_ROUTE, TRAINED_ROUTE = 'qwen38-nvfp4', 'fresh-rl-two'
ARM_ROUTES = {'trained':TRAINED_ROUTE, 'base':BASE_ROUTE}


def service_state():
    value = subprocess.check_output(['systemctl','--user','show',PARENT_SERVICE,
        '-p','ActiveState','-p','ExecMainStatus'],text=True,timeout=10)
    return dict(line.split('=',1) for line in value.splitlines())


def require_stopped_pilot(state, service, plan):
    if (state.get('phase')!='failed' or state.get('completed_updates')!=2
            or state.get('active_update') is not None
            or state.get('error')!="RuntimeError('bounded groups produced no quality contrast; no further update')"
            or service.get('ActiveState')!='failed' or service.get('ExecMainStatus')!='1'
            or plan.get('mode')!='fresh_pilot' or plan.get('initial_updates')!=2
            or plan.get('target_updates')!=4 or plan.get('max_groups_per_update')!=4
            or plan.get('bundle_sha256')!=PARENT_SHA
            or plan.get('training_sampling')!=pilot.SAMPLING
            or plan.get('dataset_manifest_sha256')!=DATA_SHA):
        raise ValueError('evaluation requires the exact bounded no-signal stop with no new update')


def wait_parent(work):
    # This attempt accepts only the already terminal no-signal stop, never a partial pilot.
    require_stopped_pilot(read_json(PARENT/'work/acceptance/STATUS.json'),service_state(),
                          read_json(PARENT/'work/acceptance/PLAN.json'))


def argument(command, flag):
    if command.count(flag)!=1:raise ValueError('ambiguous command argument: '+flag)
    return command[command.index(flag)+1]


def admit_parent(tasks):
    """Use the fully accepted two-update ancestor after a bounded no-signal stop."""
    verify_manifest(PARENT/'bundle',PARENT_SHA)
    root=PARENT/'work/acceptance';plan=read_json(root/'PLAN.json')
    require_stopped_pilot(read_json(root/'STATUS.json'),service_state(),plan)
    if (list(root.glob('update_*')) or (root/'RESULT.json').exists() or (root/'UPDATES.json').exists()):
        raise ValueError('stopped pilot attempted an unexpected optimizer update')
    first=pilot.admit_parent(tasks)  # Complete R63, saved R64 update 2 and complete R66 recovery.
    policy,template,curriculum=(first[k] for k in ('policy','template','curriculum'))
    adapter,optimizer=first['adapter'],first['optimizer']
    if (plan.get('parent_result_sha256')!=first['parent_result_sha256']
            or plan.get('parent_bundle_sha256')!=pilot.PARENT_SHA
            or plan.get('initial_adapter_sha256')!=digest(adapter/'adapter_model.safetensors')
            or plan.get('initial_optimizer_sha256')!=digest(optimizer)
            or plan.get('initial_next_group_sha256')!=digest(first['pending'])
            or plan.get('selection')!=policy or plan.get('seed')!=first['seed']
            or read_json(root/'CURRICULUM.json')!=curriculum
            or read_json(root/'PRESENTATION_REFERENCE.json')!=template):
        raise ValueError('stopped pilot changed the accepted ancestor, optimizer or policy')
    pilot.recovery.require_effect(root/'current_serving_002',adapter,pilot.recovery.ADAPTER_SHA)
    pilot.recovery.require_native(root/'current_canary_002',pilot.recovery.ADAPTER_SHA)
    paths=[first['pending']]+[root/f'group_{index:03d}/GROUP.json' for index in range(first['index']+1,first['index']+4)]
    if sorted(root.glob('group_*/GROUP.json'))!=paths[1:]:
        raise ValueError('stopped pilot changed its four-group generation bound')
    rows=[]
    for index,path in enumerate(paths,start=first['index']):
        group=read_json(path);tid=curriculum['task_order'][index]
        pilot.require_group(group,adapter_sha=pilot.recovery.ADAPTER_SHA,policy=policy,
                            task_id=tid,seed=first['seed']+100*index)
        if pilot.pilot.has_learning_signal(group['episodes']):
            raise ValueError('no-signal stop disagrees with actual group quality')
        metadata=next(row for row in curriculum['rows'] if row['task_id']==tid)
        rows.append(group_diagnostics(group,metadata,'skip_low_dense_reward_contrast'))
    if read_json(root/'GROUP_DIAGNOSTICS.json')!=rows:
        raise ValueError('stopped pilot diagnostics disagree with actual groups')
    blocked=SETUP.parent/'arc2_fresh_rl_eval_r68_20260924'
    queue=read_json(blocked/'work/QUEUE_STATUS.json')
    blocked_service=subprocess.check_output(['systemctl','--user','show','arc2-fresh-rl-eval-r68-20260924.service',
        '-p','ActiveState','-p','ExecMainStatus'],text=True,timeout=10)
    blocked_service=dict(line.split('=',1) for line in blocked_service.splitlines())
    if (queue.get('phase')!='failed' or queue.get('gpu_job_started') is not False
            or blocked_service!={'ActiveState':'failed','ExecMainStatus':'1'}
            or (blocked/'work/compare/DISPATCH_RECEIPT.json').exists()):
        raise ValueError('original four-update evaluation has not stopped without dispatch')
    identity={'adapter':str(adapter),'adapter_sha256':digest(adapter/'adapter_model.safetensors'),
        'adapter_config_sha256':digest(adapter/'adapter_config.json'),'optimizer':str(optimizer),
        'optimizer_sha256':digest(optimizer),'completed_updates':2,
        'parent_run':str(pilot.PARENT),'parent_result_sha256':first['parent_result_sha256'],
        'parent_bundle_sha256':pilot.PARENT_SHA,'next_policy_group_sha256':digest(first['pending']),
        'stopped_pilot_run':str(PARENT),'stopped_pilot_status_sha256':digest(root/'STATUS.json'),
        'stopped_pilot_bundle_sha256':PARENT_SHA,'skipped_groups':[
            {'path':str(p),'sha256':digest(p)} for p in paths],
        'decision':'The four-group bound exhausted with no learning signal. Evaluate the two fully accepted updates; no extra group or optimizer update.'}
    return identity,policy,template


def candidate_unchanged(identity):
    adapter=Path(identity['adapter'])
    if (digest(adapter/'adapter_model.safetensors')!=identity['adapter_sha256']
            or digest(adapter/'adapter_config.json')!=identity['adapter_config_sha256']
            or digest(Path(identity['optimizer']))!=identity['optimizer_sha256']
            or digest(pilot.PARENT/'work/acceptance/RESULT.json')!=identity['parent_result_sha256']
            or digest(PARENT/'work/acceptance/STATUS.json')!=identity['stopped_pilot_status_sha256']
            or any(digest(Path(row['path']))!=row['sha256'] for row in identity['skipped_groups'])):
        raise ValueError('accepted two-update candidate or stopped-pilot evidence changed')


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
    name='arc2-fresh-two-eval-'+arm+'-'+str(os.getpid());route=ARM_ROUTES[arm]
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
    parser.add_argument('--wait-for-parent',action='store_true');args=parser.parse_args()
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
        if args.wait_for_parent:wait_parent(work)
        identity,policy,template=admit_parent(tasks)
        if policy['training_boards']!='external' or policy['second_answer_phase'] is not False:
            raise ValueError('this frozen evaluation requires the selected single external-board phase')
        lock=(SETUP/'gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if pilot.fresh.gpu_processes():raise RuntimeError('another workload owns the GPU; no evaluation dispatch')
        args.output.mkdir(exist_ok=False)
        dispatched=time.time()
        plan={'mode':'comparison','comparison':'fresh_rl_two','arms':list(ARM_ROUTES),
            'arm_labels':{'base':'Fresh unmodified base','trained':'Fresh RL · 2 updates'},
            'arm_model_routes':ARM_ROUTES,'candidate_identity':identity,'parent_run':str(pilot.PARENT),
            'accepted_update_count':2,'stopped_pilot_run':str(PARENT),'unreached_pilot_target':4,
            'pilot_stop_reason':'Four permitted groups without learning signal; zero additional updates.',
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


if __name__=='__main__':main()
