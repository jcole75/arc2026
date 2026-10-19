#!/usr/bin/env python3
"""Continue a completely accepted R70 to eight updates under the revised cadence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time

import run_arc2_fresh_rl_posteval_20260924 as entry
import run_arc2_fresh_rl_pilot_20260924 as pilot
import run_arc2_fresh_rl_recovery_20260924 as recovery
from rlvr_core import (DATA, SETUP, controlled_stage_stops, digest, exact_score,
                       load_capture, read_json, write_json)
from rlvr_fresh_policy import DATA_SHA, verify_manifest
from rlvr_harness_adaptation_update import backend_audit_usable, gradient_preflight
from rlvr_harness_reward import verified_reward
from rlvr_host_verifier import score_training_predictions
from rlvr_training_diagnostics import group_diagnostics, summarize_groups

PARENT = SETUP.parent/'arc2_fresh_rl_r70_20260924'
PARENT_SHA = '5fa0b8a88c7a0cf40d92f8512126d37fcec97976dabbdaa11143a8292f244456'
PARENT_SERVICE = 'arc2-fresh-rl-r70-20260924.service'
CADENCE = {
    'next_full_comparison_after_cumulative_updates':8,
    'last_completed_comparison':str(entry.PARENT),
    'last_completed_comparison_result_sha256':entry.RESULT_SHA,
    'user_direction_date':'2026-09-24',
    'reason':'The user rejected a two-hour evaluation after every two updates. '
             'Retain every update acceptance gate; compare after eight cumulative accepted updates.',
    'supersedes_parent_after_four_evaluation_plan':True,
    'new_updates_maximum':4,
    'exhausted_group_bound_or_failure':'Stop; preserve evidence. No automatic bound extension.'}


def service_state():
    value=subprocess.check_output(['systemctl','--user','show',PARENT_SERVICE,
        '-p','ActiveState','-p','ExecMainStatus'],text=True,timeout=10)
    return dict(line.split('=',1) for line in value.splitlines())


def parent_ready(state, service):
    if state.get('phase')=='failed' or service.get('ActiveState')=='failed':
        raise RuntimeError('R70 failed; no continuation is admitted')
    if service.get('ActiveState')=='inactive':
        if (state.get('phase')!='completed' or state.get('completed_updates')!=4
                or service.get('ExecMainStatus')!='0'):
            raise RuntimeError('R70 stopped without complete four-update acceptance')
        return True
    return False


def wait_parent(work, maximum=32400):
    began=time.monotonic()
    while True:
        state=read_json(PARENT/'work/acceptance/STATUS.json');service=service_state()
        ready=parent_ready(state,service)
        write_json(work/'QUEUE_STATUS.json',{'phase':'parent_complete' if ready else 'waiting_for_r70',
            'parent_status':state,'service':service,'observed_unix':time.time(),
            'gpu_job_started':False,'target_cumulative_updates':8,'evaluation_cadence':CADENCE})
        if ready:return
        if time.monotonic()-began>maximum:raise TimeoutError('bounded R70 wait expired')
        time.sleep(10)


def checked_path(value, expected):
    if Path(value).resolve()!=expected.resolve():
        raise ValueError('artifact path differs from its accepted lineage')
    return expected


def argument(command, flag):
    if command.count(flag)!=1:raise ValueError('ambiguous update command: '+flag)
    return command[command.index(flag)+1]


def require_summary(result, plan, updates):
    required=('positive_served_effect','new_adapter_used_for_next_generation','matched_holdout_evaluation_required')
    expected={'mode':'fresh_pilot','initial_updates':2,'target_updates':4,'max_groups_per_update':4,
        'seconds_per_group':600,'siblings':4,'bundle_sha256':PARENT_SHA,
        'training_sampling':pilot.SAMPLING,'dataset_manifest_sha256':DATA_SHA,
        'kernel_profile':'torch_segmented','gradient_window':65536,'update_watchdog_seconds':7200,
        'curriculum_start_index':8,'initial_group_generated_after_admission':True,
        'initial_next_group_sha256':None}
    if (result.get('status')!='PASS' or result.get('completed_updates')!=4 or result.get('new_updates')!=2
            or result.get('plan')!=plan or result.get('updates')!=updates
            or [r.get('optimizer_updates') for r in updates]!=[3,4]
            or any(result.get(k) is not True for k in required)
            or any(plan.get(k)!=v for k,v in expected.items())):
        raise ValueError('R70 lacks its complete bounded four-update loop')


def checked_episode(folder, episode, serving_path, tasks):
    """Reparse actual captured actions and bind the independent host verifier."""
    saved=read_json(folder/'EPISODE.json')
    if any(episode.get(k)!=v for k,v in saved.items()):
        raise ValueError('group episode differs from its original episode receipt')
    replay=load_capture(folder/'capture',stops=controlled_stage_stops(folder/'records.json'))
    if replay!=saved['requests'] or saved['generated_tokens']!=sum(len(r['gen_token_ids']) for r in replay):
        raise ValueError('saved actions differ from exact HTTP capture replay')
    serving=read_json(serving_path);sha=serving['serving_adapter_identity']['original_adapter_sha256']
    if (saved.get('valid') is not True or saved.get('policy_adapter_sha256')!=sha
            or saved.get('protocol_isolation_verified') is not True or saved.get('second_answer_phase') is not False
            or digest(folder/'FINALIZER_RECEIPT.json')!=saved['finalizer_receipt_sha256']):
        raise ValueError('episode lacks frozen, isolated current-policy answers')
    launch=read_json(folder/'LAUNCH_VERIFIED.json')
    if (launch.get('status')!='PASS' or launch.get('policy_sha256')!=sha
            or launch.get('serving_receipt_sha256')!=digest(serving_path)):
        raise ValueError('episode launch is not bound to the served adapter')
    for request in replay:
        capture=Path(request['capture']);checked_path(capture.parent,folder/'capture')
        injection=read_json(capture/'result.json')['usage_injection']
        if (injection.get('policy_adapter_sha256')!=sha
                or injection.get('serving_receipt')!=str(serving_path.resolve())):
            raise ValueError('forwarded generation did not use the accepted adapter')
    rows=read_json(folder/'records.json')['records'];tid=saved['task_id']
    pilot.fresh.require_episode_isolation(rows)
    host=read_json(folder/'HOST_TRAINING_RECEIPT.json')
    if (saved.get('host_phase_receipts')!={'first':host} or host.get('training_only') is not True
            or host.get('source_sha256')!=hashlib.sha256((rows[0].get('solver_source_final') or '').encode()).hexdigest()
            or saved.get('training_metrics')!=host['metrics']):
        raise ValueError('independent training verification source changed')
    task=tasks[tid]
    if score_training_predictions(task,host['predictions'],source_written=rows[0].get('source_written') is True)!=host['metrics']:
        raise ValueError('host training metrics differ from actual saved predictions')
    actual=pilot.fresh.audit_evaluation_records({tid:task},rows)
    if actual!=read_json(folder/'EXECUTION_INTEGRITY.json'):
        raise ValueError('episode execution receipts changed')
    template=read_json(PARENT/'work/acceptance/PRESENTATION_REFERENCE.json')
    reference=pilot.fresh.task_reference(template,tid,task)
    presentation=pilot.fresh.audit_presentation(folder,{tid:task},reference,final=True,records=rows)
    capture=pilot.fresh.audit_evaluation_capture(folder/'capture',sampling=pilot.SAMPLING['parameters'])
    if (presentation!=read_json(folder/'PRESENTATION_INTEGRITY.json')
            or capture!=read_json(folder/'TOOL_INTEGRITY.json')
            or capture['model_ids']!=[pilot.fresh.HARNESS_MODEL_ID]
            or any(capture[k]!=template[k] for k in ('system_prompt_sha256','tool_schema_sha256'))):
        raise ValueError('actual captured presentation or tools differ from the frozen policy')
    return {'requests':len(replay),'actions':saved['generated_tokens']}


def checked_group(path, index, adapter, serving_path, first, tasks, gold):
    group=read_json(path);tid=first['curriculum']['task_order'][index]
    pilot.require_group(group,adapter_sha=digest(adapter/'adapter_model.safetensors'),
        policy=first['policy'],task_id=tid,seed=first['seed']+100*index)
    if group['identity']['input_sha256']!=hashlib.sha256(json.dumps(tasks[tid],sort_keys=True).encode()).hexdigest():
        raise ValueError('group task changed')
    for episode in group['episodes']:
        checked_episode(path.parent/episode['episode_id'],episode,serving_path,tasks)
        fraction=exact_score(episode['selected'],gold[tid])
        reward=verified_reward(query_exact_fraction=fraction,query_count=len(tasks[tid]['test']),
            generated_tokens=episode['generated_tokens'],metrics=episode['training_metrics'])
        if (episode.get('query_exact_fraction')!=fraction or episode.get('reward_components')!=reward
                or episode.get('reward')!=reward['reward']):
            raise ValueError('group reward differs from host-only frozen answer scoring')
    return group


def admit_parent(tasks):
    verify_manifest(PARENT/'bundle',PARENT_SHA);root=PARENT/'work/acceptance'
    state=read_json(root/'STATUS.json')
    if not parent_ready(state,service_state()):raise ValueError('R70 acceptance is still pending')
    if read_json(root/'TERMINAL.json').get('finished_unix',0)<state.get('observed_unix',0):
        raise ValueError('parent cleanup is incomplete')
    result,plan,updates=(read_json(root/name) for name in ('RESULT.json','PLAN.json','UPDATES.json'))
    require_summary(result,plan,updates)
    first=entry.admit_parent(tasks)  # Rechecks R69 and the complete R63/R64/R66/R67 chain.
    policy,template,curriculum=(first[k] for k in ('policy','template','curriculum'))
    adapter,optimizer=first['adapter'],first['optimizer'];index=first['index']
    if (index!=8 or first['pending'] is not None
            or plan.get('parent_result_sha256')!=first['parent_result_sha256']
            or plan.get('parent_bundle_sha256')!=entry.PARENT_SHA
            or plan.get('initial_adapter_sha256')!=digest(adapter/'adapter_model.safetensors')
            or plan.get('initial_optimizer_sha256')!=digest(optimizer)
            or plan.get('assessed_evaluation')!=first['assessed_evaluation']
            or plan.get('selection')!=policy or plan.get('seed')!=first['seed']
            or read_json(root/'CURRICULUM.json')!=curriculum
            or read_json(root/'PRESENTATION_REFERENCE.json')!=template):
        raise ValueError('R70 ancestor, assessment, optimizer, or policy changed')
    serving=recovery.require_effect(root/'current_serving_002',adapter,digest(adapter/'adapter_model.safetensors'))
    recovery.require_native(root/'current_canary_002',digest(adapter/'adapter_model.safetensors'))
    checked_episode(root/'current_canary_002',read_json(root/'current_canary_002/EPISODE.json'),serving,tasks)
    metadata={row['task_id']:row for row in curriculum['rows']}
    gold=read_json(DATA/'grader/train_solutions.json');diagnostics=[];group_paths=[]
    for number,row in zip((3,4),updates,strict=True):
        update=root/f'update_{number:03d}';command=read_json(root/f'update_{number:03d}.command.json')
        checked_path(argument(command,'--adapter'),adapter);checked_path(argument(command,'--optimizer'),optimizer)
        checked_path(argument(command,'--output'),update)
        if (argument(command,'--max-sequence-tokens')!='65536' or argument(command,'--kernel-profile')!='torch_segmented'
                or argument(command,'--lr')!='2e-6' or '--allow-prefix-gradient' in command):
            raise ValueError('updater changed full-context gradient or learning contract')
        for attempt in range(4):
            path=root/f'group_{index:03d}/GROUP.json'
            group=checked_group(path,index,adapter,serving,first,tasks,gold);group_paths.append(path)
            chosen=pilot.has_learning_signal(group['episodes']);tid=group['identity']['task_id']
            if chosen:break
            diagnostics.append(group_diagnostics(group,metadata[tid],'skip_low_dense_reward_contrast'))
            if attempt==3:raise ValueError('update exceeded the four-group learning bound')
            index+=1
        checked_path(argument(command,'--group'),path)
        actual,preflight=read_json(update/'RESULT.json'),read_json(update/'PREFLIGHT.json')
        pilot.require_continued_update(actual,preflight,prior_updates=number-1,
            original_sha=digest(adapter/'adapter_model.safetensors'),group_sha=digest(path))
        expected=gradient_preflight(group['episodes'],65536)
        audit=read_json(update/'BACKEND_AUDIT.json');selection=audit['gradient_selection']
        progress=read_json(update/'PROGRESS.json');count=len(expected['requests'])
        if (any(preflight.get(k)!=v for k,v in expected.items()) or actual.get('backend_audit')!=audit
                or not backend_audit_usable(audit) or audit.get('tokens')!=expected['rollout_tokens']
                or selection.get('selected_tokens')!=expected['rollout_tokens']
                or selection.get('selected_requests')!=count or selection.get('total_requests')!=count
                or progress.get('phase')!='backpropagation' or progress.get('request')!=count
                or progress.get('requests')!=count):
            raise ValueError('full captured-action replay or differentiated coverage is incomplete')
        diagnostics.append(group_diagnostics(group,metadata[tid],'update_verified',actual))
        adapter,optimizer=update/'policy_adapter',update/'optimizer.pt'
        if (row.get('result_sha256')!=digest(update/'RESULT.json')
                or row.get('adapter_sha256')!=actual['adapter_sha256']
                or actual['adapter_sha256']!=digest(adapter/'adapter_model.safetensors')
                or row.get('optimizer_sha256')!=actual['optimizer_sha256']
                or actual['optimizer_sha256']!=digest(optimizer)):
            raise ValueError('updated adapter or optimizer identity changed')
        serving=recovery.require_effect(root/f'updated_serving_{number:03d}',adapter,actual['adapter_sha256'])
        gate=root/f'updated_canary_{number:03d}';recovery.require_native(gate,actual['adapter_sha256'])
        checked_episode(gate,read_json(gate/'EPISODE.json'),serving,tasks)
        if digest(serving)!=row['serving_receipt_sha256'] or digest(gate/'ACCEPTANCE.json')!=row['canary_acceptance_sha256']:
            raise ValueError('post-update acceptance receipt changed')
        index+=1;pending=root/f'group_{index:03d}/GROUP.json'
        checked_path(row['next_policy_group'],pending)
        if digest(pending)!=row['next_policy_group_sha256']:raise ValueError('subsequent generation identity changed')
        if number==4:
            group=checked_group(pending,index,adapter,serving,first,tasks,gold);group_paths.append(pending)
            diagnostics.append(group_diagnostics(group,metadata[group['identity']['task_id']],'next_policy_rollout_verified'))
    if (sorted(root.glob('group_*/GROUP.json'))!=group_paths
            or sorted(p.name for p in root.glob('update_*.command.json'))!=['update_003.command.json','update_004.command.json']
            or read_json(root/'GROUP_DIAGNOSTICS.json')!=diagnostics
            or read_json(root/'TRAINING_DIAGNOSTICS.json')!=summarize_groups(diagnostics)):
        raise ValueError('parent groups, optimization count, or retained diagnostics changed')
    checked_path(result['adapter'],adapter);checked_path(result['optimizer'],optimizer)
    checked_path(result['next_policy_group'],pending)
    if (result['adapter_sha256']!=digest(adapter/'adapter_model.safetensors')
            or result['optimizer_sha256']!=digest(optimizer) or result['next_policy_group_sha256']!=digest(pending)):
        raise ValueError('final parent identity changed')
    return {'adapter':adapter,'optimizer':optimizer,'pending':pending,'index':index,
        'policy':policy,'template':template,'curriculum':curriculum,'seed':first['seed'],
        'parent_result_sha256':digest(root/'RESULT.json'),'evaluation_cadence':dict(CADENCE)}


def main():
    pilot.main(parent_admitter=admit_parent,initial_updates=4,target_updates=8,
        parent_path=PARENT,parent_sha=PARENT_SHA,parent_waiter=wait_parent)


if __name__=='__main__':main()
