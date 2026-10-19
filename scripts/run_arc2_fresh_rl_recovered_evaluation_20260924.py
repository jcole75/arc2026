#!/usr/bin/env python3
"""Fresh matched holdout30 evaluation after the complete four-update pilot."""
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

PARENT = SETUP.parent/'arc2_fresh_rl_r67_20260924'
PARENT_SHA = '7ef008661824d0330cf5d0f92281fdcca7d678a5b1c4039b103eeb77cecb3660'
PARENT_SERVICE = 'arc2-fresh-rl-r67-20260924.service'
INITIAL_UPDATES = 2
BASE_ROUTE, TRAINED_ROUTE = 'qwen38-nvfp4', 'fresh-rl-four'
ARM_ROUTES = {'trained':TRAINED_ROUTE, 'base':BASE_ROUTE}


def service_state():
    value = subprocess.check_output(['systemctl','--user','show',PARENT_SERVICE,
        '-p','ActiveState','-p','ExecMainStatus'],text=True,timeout=10)
    return dict(line.split('=',1) for line in value.splitlines())


def parent_ready(state, service):
    if state.get('phase') == 'failed' or service.get('ActiveState') == 'failed':
        raise RuntimeError('R67 failed; no matched evaluation is admitted')
    if service.get('ActiveState') == 'inactive':
        if state.get('phase') != 'completed' or service.get('ExecMainStatus') != '0':
            raise RuntimeError('R67 stopped without complete successful acceptance')
        return True
    return False


def wait_parent(work, maximum=36000):
    began=time.monotonic()
    while True:
        state=read_json(PARENT/'work/acceptance/STATUS.json');service=service_state()
        ready=parent_ready(state,service)
        write_json(work/'QUEUE_STATUS.json',{'phase':'parent_complete' if ready else 'waiting_for_r67',
            'parent_status':state,'service':service,'observed_unix':time.time(),'gpu_job_started':False,
            'purpose':'Fresh base/trained holdout30; no optimizer updates.'})
        if ready:return
        if time.monotonic()-began>maximum:raise TimeoutError('bounded R67 wait expired')
        time.sleep(10)


def require_summary(result, plan, updates):
    if (result.get('status')!='PASS' or result.get('completed_updates')!=4
            or result.get('new_updates')!=2 or result.get('plan')!=plan
            or result.get('updates')!=updates or len(updates)!=2
            or [r.get('optimizer_updates') for r in updates]!=[3,4]
            or any(result.get(k) is not True for k in ('positive_served_effect',
                'new_adapter_used_for_next_generation','matched_holdout_evaluation_required'))
            or plan.get('mode')!='fresh_pilot' or plan.get('target_updates')!=4
            or plan.get('initial_updates')!=INITIAL_UPDATES or plan.get('bundle_sha256')!=PARENT_SHA
            or plan.get('training_sampling')!=pilot.SAMPLING
            or plan.get('dataset_manifest_sha256')!=DATA_SHA):
        raise ValueError('pilot lacks a complete accepted four-update loop')


def checked_path(value, expected):
    if Path(value).resolve()!=expected.resolve():
        raise ValueError('candidate provenance path differs from its frozen update')
    return expected


def argument(command, flag):
    if command.count(flag)!=1:raise ValueError('ambiguous update command: '+flag)
    return command[command.index(flag)+1]


def admit_parent(tasks):
    """Revalidate the actual optimizer and post-update generation chain, not aliases."""
    verify_manifest(PARENT/'bundle',PARENT_SHA)
    root=PARENT/'work/acceptance'
    if not parent_ready(read_json(root/'STATUS.json'),service_state()):
        raise ValueError('four-update parent acceptance is still pending')
    result,plan,updates=(read_json(root/name) for name in ('RESULT.json','PLAN.json','UPDATES.json'))
    require_summary(result,plan,updates)
    first=pilot.admit_parent(tasks)  # Pins R63, saved R64 update 2 and the complete zero-update R66 recovery.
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
        raise ValueError('pilot changed its accepted ancestor, optimizer, or policy')
    for number,row in zip((3,4),updates,strict=True):
        update=root/f'update_{number:03d}'
        command=read_json(root/f'update_{number:03d}.command.json')
        checked_path(argument(command,'--adapter'),adapter)
        checked_path(argument(command,'--optimizer'),optimizer)
        checked_path(argument(command,'--output'),update)
        group_path=Path(argument(command,'--group')).resolve()
        if not (group_path.is_relative_to(root.resolve()) or group_path==first['pending'].resolve()):
            raise ValueError('update used a group outside the accepted lineage')
        group=read_json(group_path);tid=group['identity']['task_id']
        index=curriculum['task_order'].index(tid);old_sha=digest(adapter/'adapter_model.safetensors')
        pilot.require_group(group,adapter_sha=old_sha,policy=policy,task_id=tid,
                            seed=first['seed']+100*index)
        actual,preflight=read_json(update/'RESULT.json'),read_json(update/'PREFLIGHT.json')
        pilot.require_continued_update(actual,preflight,prior_updates=number-1,
            original_sha=old_sha,group_sha=digest(group_path))
        adapter,optimizer=update/'policy_adapter',update/'optimizer.pt'
        if (row.get('result_sha256')!=digest(update/'RESULT.json')
                or row.get('adapter_sha256')!=actual['adapter_sha256']
                or actual['adapter_sha256']!=digest(adapter/'adapter_model.safetensors')
                or row.get('optimizer_sha256')!=actual['optimizer_sha256']
                or actual['optimizer_sha256']!=digest(optimizer)):
            raise ValueError('pilot update adapter or optimizer identity changed')
        receipts=list((root/f'updated_serving_{number:03d}').glob('*.SERVING.json'))
        if len(receipts)!=1:raise ValueError('ambiguous post-update serving receipt')
        served=read_json(receipts[0]);identity=served['serving_adapter_identity']
        if (digest(receipts[0])!=row.get('serving_receipt_sha256')
                or served.get('profile')!='full_support_029'
                or served.get('sampling')!=pilot.SAMPLING['parameters']
                or served.get('adapter_effect',{}).get('activation_demonstrated') is not True
                or identity.get('zero_delta') is not False
                or identity.get('original_adapter_sha256')!=actual['adapter_sha256']
                or identity.get('adapter_config_sha256')!=digest(adapter/'adapter_config.json')):
            raise ValueError('pilot update lacks its positive live effect')
        gate_root=root/f'updated_canary_{number:03d}'
        gate=read_json(gate_root/'ACCEPTANCE.json');episode=read_json(gate_root/'EPISODE.json')
        if (digest(gate_root/'ACCEPTANCE.json')!=row.get('canary_acceptance_sha256')
                or gate.get('status')!='PASS' or gate.get('query_labels_used') is not False
                or gate.get('policy_adapter_sha256')!=actual['adapter_sha256']
                or episode.get('valid') is not True
                or episode.get('policy_adapter_sha256')!=actual['adapter_sha256']
                or episode.get('protocol_isolation_verified') is not True):
            raise ValueError('pilot update lacks accepted native generation')
        pending=Path(row['next_policy_group']).resolve()
        if not pending.is_relative_to(root.resolve()) or digest(pending)!=row['next_policy_group_sha256']:
            raise ValueError('pilot subsequent group identity changed')
        next_group=read_json(pending);next_tid=next_group['identity']['task_id']
        if curriculum['task_order'].index(next_tid)!=index+1:
            raise ValueError('post-update group did not advance the curriculum')
        pilot.require_group(next_group,adapter_sha=actual['adapter_sha256'],policy=policy,
            task_id=next_tid,seed=first['seed']+100*(index+1))
    checked_path(result['adapter'],adapter);checked_path(result['optimizer'],optimizer)
    checked_path(result['next_policy_group'],pending)
    identity={'adapter':str(adapter),'adapter_sha256':digest(adapter/'adapter_model.safetensors'),
        'adapter_config_sha256':digest(adapter/'adapter_config.json'),'optimizer':str(optimizer),
        'optimizer_sha256':digest(optimizer),'completed_updates':4,
        'parent_result_sha256':digest(root/'RESULT.json'),'parent_bundle_sha256':PARENT_SHA,
        'next_policy_group_sha256':digest(pending)}
    if any(result.get(k)!=identity[k] for k in ('adapter_sha256','optimizer_sha256','next_policy_group_sha256')):
        raise ValueError('final candidate differs from the fourth accepted update')
    return identity,policy,template


def candidate_unchanged(identity):
    adapter=Path(identity['adapter'])
    if (digest(adapter/'adapter_model.safetensors')!=identity['adapter_sha256']
            or digest(adapter/'adapter_config.json')!=identity['adapter_config_sha256']
            or digest(Path(identity['optimizer']))!=identity['optimizer_sha256']
            or digest(PARENT/'work/acceptance/RESULT.json')!=identity['parent_result_sha256']):
        raise ValueError('accepted candidate identity changed during evaluation')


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
    name='arc2-fresh-eval-'+arm+'-'+str(os.getpid());route=ARM_ROUTES[arm]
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
        plan={'mode':'comparison','comparison':'fresh_rl_four','arms':list(ARM_ROUTES),
            'arm_labels':{'base':'Fresh unmodified base','trained':'Fresh RL · 4 updates'},
            'arm_model_routes':ARM_ROUTES,'candidate_identity':identity,'parent_run':str(PARENT),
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
