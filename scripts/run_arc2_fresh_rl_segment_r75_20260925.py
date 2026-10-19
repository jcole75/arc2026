#!/usr/bin/env python3
"""Run the separately admitted accepted14-to-32 continuation after R74."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import run_arc2_fresh_rl_acceptance_20260924 as fresh
from rlvr_core import DATA, INITIAL_SHA, PYTHON, SETUP, digest, read_json, validate_data, write_json
from rlvr_fresh_policy import DATA_SHA, balanced_curriculum, require_update, verify_manifest
from rlvr_harness_reward import REWARD_V2, has_learning_signal
from rlvr_sampling import training_sampling_profile
from rlvr_serving import start_pinned_server
from rlvr_training_diagnostics import group_diagnostics, summarize_groups

HERE = Path(__file__).resolve().parent
PARENT = SETUP.parent/'arc2_fresh_rl_r74_20260925_prepared'
PARENT_SHA = 'ecb2abbd060e5d8a8b179efc37b8d7613e9dc9881e85bf8b84dcdd10bd4bb56c'
PARENT_SERVICE = 'arc2-fresh-rl-r74-20260925.service'
SAMPLING = training_sampling_profile('full_support')


def service_state():
    output = subprocess.run(['systemctl','--user','show',PARENT_SERVICE,
        '-p','ActiveState','-p','ExecMainStatus'],capture_output=True,text=True,check=True,timeout=10)
    return dict(line.split('=',1) for line in output.stdout.splitlines())


def parent_ready(state, service):
    raise ValueError('R75 requires its explicit hash-bound R74 parent waiter')


def wait_parent(work, maximum=14400):
    raise ValueError('R75 requires its explicit hash-bound R74 parent waiter')


def require_group(group, *, adapter_sha, policy, task_id, seed):
    identity, episodes = group.get('identity',{}), group.get('episodes',[])
    expected = {'policy_sha256':adapter_sha,'task_id':task_id,
        'dataset_manifest_sha256':DATA_SHA,'reward_version':REWARD_V2,
        'group_size':4,'episode_seconds':600,'policy':policy,'seed':seed,
        'backend':'BF16 vLLM0.29 without speculative decoding'}
    if (group.get('valid') is not True or group.get('valid_siblings') != 4
            or len(episodes) != 4 or any(identity.get(k) != v for k,v in expected.items())):
        raise ValueError('group policy, curriculum, dataset, or sibling identity mismatch')
    if {e.get('episode_id') for e in episodes} != {f'episode_{i}' for i in range(4)}:
        raise ValueError('missing or duplicated sibling')
    contract = {'version':'full_support_029_v1','parameters':SAMPLING['parameters'],
                'logprobs_mode':'raw_logprobs'}
    for episode in episodes:
        if (episode.get('valid') is not True or episode.get('task_id') != task_id
                or episode.get('seed') != seed+int(episode['episode_id'].removeprefix('episode_'))
                or episode.get('policy_adapter_sha256') != adapter_sha
                or episode.get('protocol_isolation_verified') is not True
                or episode.get('second_answer_phase') != policy['second_answer_phase']
                or episode.get('training_metrics',{}).get('reward_receipt_version') != 'host_predictions_v1'
                or not episode.get('requests')):
            raise ValueError('sibling lacks current-policy or independent verification evidence')
        for request in episode['requests']:
            if (request.get('sampling') != contract
                    or request.get('tool_integrity',{}).get('valid') is not True
                    or request.get('model') != fresh.HARNESS_MODEL_ID):
                raise ValueError('trajectory does not match declared sampling, tools, or route')


def require_invalid_candidate(group, *, adapter_sha, policy, task_id, seed):
    """Account for a complete, unusable four-sibling attempt without training on it."""
    identity, episodes = group.get('identity', {}), group.get('episodes', [])
    expected = {'policy_sha256':adapter_sha, 'task_id':task_id,
        'dataset_manifest_sha256':DATA_SHA, 'reward_version':REWARD_V2,
        'group_size':4, 'episode_seconds':600, 'policy':policy, 'seed':seed,
        'backend':'BF16 vLLM0.29 without speculative decoding'}
    if (len(episodes) != 4 or group.get('valid_siblings') != sum(e.get('valid') is True for e in episodes)
            or group.get('valid_siblings') == 4
            or any(identity.get(k) != v for k, v in expected.items())):
        raise ValueError('invalid candidate lacks complete current-policy identity')
    if {e.get('episode_id') for e in episodes} != {f'episode_{i}' for i in range(4)}:
        raise ValueError('invalid candidate sibling IDs changed')
    for episode in episodes:
        sibling = int(episode['episode_id'].removeprefix('episode_'))
        if episode.get('task_id') != task_id:
            raise ValueError('invalid candidate task changed')
        if episode.get('valid') is True:
            if (episode.get('seed') != seed+sibling
                    or episode.get('policy_adapter_sha256') != adapter_sha
                    or episode.get('protocol_isolation_verified') is not True
                    or not episode.get('requests')):
                raise ValueError('valid sibling in invalid candidate lacks evidence')
        elif not episode.get('error'):
            raise ValueError('invalid sibling lacks its failure reason')


def require_continued_update(result, preflight, *, prior_updates, original_sha, group_sha,
                             maximum_updates=8):
    gradient = result.get('backend_audit',{}).get('gradient_selection',{})
    if (maximum_updates not in (8,32) or not 1 <= prior_updates < maximum_updates or result.get('status') != 'PASS'
            or result.get('native_rl_update') is not True
            or result.get('optimizer_updates') != prior_updates+1
            or result.get('optimizer_state_preserved') is not True
            or result.get('group_sha256') != group_sha
            or result.get('full_gradient_coverage') is not True
            or result.get('adapter_sha256') in (None,original_sha)
            or result.get('changed_adapter_tensors',0) <= 0
            or preflight.get('max_sequence_tokens') != 65536 or preflight.get('dropped_tokens') != 0
            or result.get('backend_audit',{}).get('usable_with_correction') is not True
            or gradient.get('selected_fraction') != 1 or gradient.get('skipped_requests') != 0):
        raise ValueError('continued update failed optimizer lineage, replay, or complete-gradient acceptance')
    for key in ('gradient_norm','loss'):
        value = result.get(key,float('nan'))
        if not math.isfinite(value) or (key == 'gradient_norm' and value <= 0):
            raise ValueError('nonfinite or missing gradient')


def require_extended_update_files(update, previous_optimizer, group, number):
    """Independently validate saved optimizer counters and complete action coverage."""
    from run_arc2_fresh_rl_eight_update_evaluation_20260924 import require_optimizer_continuity
    from rlvr_harness_adaptation_update import backend_audit_usable, gradient_preflight
    result=read_json(update/'RESULT.json');preflight=read_json(update/'PREFLIGHT.json')
    audit=read_json(update/'BACKEND_AUDIT.json');progress=read_json(update/'PROGRESS.json')
    expected=gradient_preflight(group['episodes'],65536)
    count=len(expected['requests']);selection=audit['gradient_selection']
    kernel=result['training_runtime']['kernel_profile']
    if (any(preflight.get(k)!=v for k,v in expected.items())
            or result.get('backend_audit')!=audit or not backend_audit_usable(audit)
            or audit.get('tokens')!=expected['rollout_tokens']
            or selection.get('selected_tokens')!=expected['rollout_tokens']
            or selection.get('selected_requests')!=count or selection.get('total_requests')!=count
            or progress.get('phase')!='backpropagation' or progress.get('request')!=count
            or progress.get('requests')!=count or kernel.get('profile')!='torch_segmented'
            or kernel.get('recurrent_state_detached') is not False
            or 'FP32' not in kernel.get('delta_compute','')):
        raise ValueError('extended update lacks complete replay, connected gradients or numerical acceptance')
    require_optimizer_continuity(previous_optimizer,update/'optimizer.pt',number,result['adapter_sha256'])


def admit_parent(tasks):
    raise ValueError('R75 requires the explicit R74 stopped-parent admitter')


def main(*, parent_admitter=None, initial_updates=1, parent_path=None, parent_sha=None,
         parent_waiter=None, fresh_initial_group=False, target_updates=4,
         extended_contract=None):
    extended = (initial_updates,target_updates)==(14,32)
    if ((initial_updates,target_updates) not in ((14,32),)
            or extended != (extended_contract is not None)):
        raise ValueError('R75 requires accepted14-to-32 and its separately admitted contract')
    parent_admitter = parent_admitter or admit_parent
    parent_path, parent_sha = parent_path or PARENT, parent_sha or PARENT_SHA
    parent_waiter = parent_waiter or wait_parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--wait-for-parent',action='store_true')
    parser.add_argument('--preflight-only',action='store_true')
    # This new entry is exclusively the separately admitted 13-to-32 segment.
    args = parser.parse_args()
    verify_manifest(args.bundle)
    verify_manifest(parent_path/'bundle',parent_sha)
    source = args.bundle.resolve()/'harness'
    fresh.validate_evaluation_source(source)
    if digest(DATA/'MANIFEST.json') != DATA_SHA:
        raise ValueError('dataset manifest changed')
    tasks = validate_data()
    if args.preflight_only:
        print(json.dumps({'status':'PREPARED_NOT_GPU_ACCEPTED','parent_bundle_sha256':parent_sha,
            'bundle_sha256':digest(args.bundle/'SHA256SUMS'),'target_cumulative_updates':target_updates,
            'parent_complete_loop_required':True,'eligible_tasks':len(tasks)}))
        return
    work = args.output.parent
    work.mkdir(parents=True,exist_ok=True)
    server = trainer = lock = None
    completed, active_update, active_gate = initial_updates, None, None
    began = time.monotonic()
    def status(phase,**extra):
        write_json(args.output/'STATUS.json',{'phase':phase,'observed_unix':time.time(),
            'elapsed_seconds':time.monotonic()-began,'completed_updates':completed,
            'active_update':active_update,'active_gate':active_gate,**extra})
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('terminated')))
    try:
        if args.wait_for_parent:
            parent_waiter(work)
        parent = parent_admitter(tasks)
        args.output.mkdir(exist_ok=False)
        policy, template, curriculum = parent['policy'],parent['template'],parent['curriculum']
        adapter,optimizer,pending,index = (parent[k] for k in ('adapter','optimizer','pending','index'))
        if (pending is None) != fresh_initial_group:
            raise ValueError('fresh group entry must be explicit; no missing inherited group')
        if fresh_initial_group or not parent.get('bounded_predecessor_stop'):
            raise ValueError('R75 requires inherited group33 after verified R74 stop')
        if target_updates == 8 and parent.get('evaluation_cadence',{}).get('next_full_comparison_after_cumulative_updates') != 8:
            raise ValueError('eight-update continuation requires the explicit revised evaluation cadence')
        if extended and (parent.get('extended_contract') != extended_contract
                or not extended_contract
                or parent.get('evaluation_cadence',{}).get('next_full_comparison_after_cumulative_updates') != 32
                or parent.get('assessed_evaluation',{}).get('status') != 'ASSESSED'):
            raise ValueError('extended continuation requires completed assessment and explicit revised cadence')
        if extended and index+4*(target_updates-initial_updates) >= len(curriculum['task_order']):
            raise ValueError('extended segment exceeds the remaining one-pass curriculum; no implicit replay')
        metadata = {row['task_id']:row for row in curriculum['rows']}
        os.environ['ARC2_RLVR_TRAINING_SAMPLING'] = 'full_support'
        os.environ['ARC2_EVAL_SYSTEM_DATE'] = policy['system_date']
        plan = {'mode':'fresh_pilot','target_updates':target_updates,'initial_updates':initial_updates,
            'maximum_pilot_updates_before_matched_holdout':32 if extended else 8,'max_groups_per_update':4,
            'seconds_per_group':600,'siblings':4,'seed':parent['seed'],
            'selection':policy,'training_sampling':SAMPLING,'dataset_manifest_sha256':DATA_SHA,
            'parent_run':str(parent_path),'parent_bundle_sha256':parent_sha,
            'parent_result_sha256':parent['parent_result_sha256'],
            'bundle_sha256':digest(args.bundle/'SHA256SUMS'),
            'initial_adapter_sha256':digest(adapter/'adapter_model.safetensors'),
            'initial_optimizer_sha256':digest(optimizer),
            'initial_next_group_sha256':digest(pending) if pending is not None else None,
            'kernel_profile':'torch_segmented','gradient_window':65536,
            'training_backend':'BF16 vLLM0.29 qwen3_xml, no speculative decoding; HF BF16 replay',
            'update_watchdog_seconds':7200,'accuracy_improvement_claimed':False,
            'after_completion':'Fresh matched base/trained holdout30 evaluation before more pilot updates.'}
        if fresh_initial_group:
            plan.update(curriculum_start_index=index,initial_group_generated_after_admission=True,
                        assessed_evaluation=parent['assessed_evaluation'])
        if target_updates == 8:
            plan['evaluation_cadence']=parent['evaluation_cadence']
        if extended:
            plan.update(extended_contract=extended_contract,
                        evaluation_cadence=parent['evaluation_cadence'],
                        assessed_evaluation=parent['assessed_evaluation'],
                        inherited_update15_candidate_groups=[32,33],
                        remaining_update15_candidate_groups=[34,35],
                        optimizer_counter_check='All 992 finite states increment exactly once after every update.',
                        replay_randomness='Deterministic per-group seeding; dropout disabled. Saved RNG fields are diagnostic, not restored resume state.')
        write_json(args.output/'PLAN.json',plan)
        write_json(args.output/'CURRICULUM.json',curriculum)
        write_json(args.output/'PRESENTATION_REFERENCE.json',template)
        lock = (SETUP/'gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if fresh.gpu_processes():
            raise RuntimeError('another workload owns the GPU; no pilot dispatch')
        write_json(args.output/'DISPATCH_RECEIPT.json',{'observed_unix':time.time(),
            'parent_result_sha256':parent['parent_result_sha256'],'gpu_free':True,
            'exclusive_lock':str(SETUP/'gpu.lock')})
        write_json(work/'QUEUE_STATUS.json',{'phase':'dispatched','observed_unix':time.time(),
                                           'parent_result_sha256':parent['parent_result_sha256']})
        def serve_current(folder):
            folder.mkdir()
            owned = start_pinned_server(folder,fresh.MODEL,SETUP/'reference-tokenizer',adapter,
                fresh.BASE_MODEL_ID,fresh.HARNESS_MODEL_ID,4,fresh.spawn,source,fresh.wait_ready,
                profile='full_support_029')
            os.environ['ARC2_RLVR_SERVING_RECEIPT'] = str(owned.receipt_path.resolve())
            receipt = read_json(owned.receipt_path)
            if receipt['adapter_effect'].get('activation_demonstrated') is not True:
                fresh.stop_owned(owned)
                raise ValueError('continuation adapter has no positive live effect')
            if extended:
                try:
                    from run_arc2_fresh_rl_eight_update_evaluation_20260924 import require_export
                    require_export(adapter,owned.receipt_path)
                except BaseException:
                    fresh.stop_owned(owned)
                    raise
            return owned
        diagnostics, updates = [], []
        def record_group(group, tid, disposition, result=None):
            row=group_diagnostics(group,metadata[tid],disposition,result)
            existing=next((i for i,v in enumerate(diagnostics) if v['task_id']==tid),None)
            if existing is None:diagnostics.append(row)
            else:diagnostics[existing]=row
            write_json(args.output/'GROUP_DIAGNOSTICS.json',diagnostics)
            write_json(args.output/'TRAINING_DIAGNOSTICS.json',summarize_groups(diagnostics))
        if fresh_initial_group:
            active_gate=f'current_canary_{completed:03d}'
            status('current_policy_native_acceptance')
            server=serve_current(args.output/f'current_serving_{completed:03d}')
            canary=fresh.native_gate(args.output/active_gate,tasks,source,policy,template,
                                     parent['seed']+10000*completed)
            if canary['policy_adapter_sha256'] != digest(adapter/'adapter_model.safetensors'):
                raise ValueError('initial native generation used a different adapter')
            tid=curriculum['task_order'][index]
            status('collecting_rollouts',task_id=tid,group=index)
            folder=args.output/f'group_{index:03d}'
            fresh.collect_group(folder,tid,tasks[tid],adapter,source,policy,template,
                                parent['seed']+100*index,600)
            pending=folder/'GROUP.json'
        while completed < target_updates:
            # R74 already consumed group32 and group33 for update15.
            for attempt in range(1 if completed == 14 else 0, 4):
                group = read_json(pending);tid=curriculum['task_order'][index]
                old_sha = digest(adapter/'adapter_model.safetensors')
                invalid = any(not e.get('valid') for e in group['episodes'])
                chosen = not invalid and has_learning_signal(group['episodes'])
                disposition=('group_invalid' if any(not e.get('valid') for e in group['episodes'])
                    else 'admitted_for_update' if chosen else 'skip_low_dense_reward_contrast')
                record_group(group,tid,disposition)
                if invalid:
                    require_invalid_candidate(group,adapter_sha=old_sha,policy=policy,task_id=tid,
                                              seed=parent['seed']+100*index)
                    if completed == 14 and attempt == 1 and index == 33:
                        if digest(pending) != parent['inherited_invalid_group_sha256']:
                            raise ValueError('R74 inherited invalid group33 changed')
                else:
                    require_group(group,adapter_sha=old_sha,policy=policy,task_id=tid,
                                  seed=parent['seed']+100*index)
                if chosen:
                    break
                if attempt == 3:
                    raise RuntimeError('bounded groups produced no quality contrast; no further update')
                if server is None:
                    active_gate=f'current_canary_{completed:03d}'
                    status('current_policy_native_acceptance')
                    server=serve_current(args.output/f'current_serving_{completed:03d}')
                    fresh.native_gate(args.output/active_gate,tasks,source,policy,template,
                                      parent['seed']+10000*completed)
                index+=1;tid=curriculum['task_order'][index]
                status('collecting_rollouts',task_id=tid,group=index)
                folder=args.output/f'group_{index:03d}'
                fresh.collect_group(folder,tid,tasks[tid],adapter,source,policy,template,
                                    parent['seed']+100*index,600)
                pending=folder/'GROUP.json'
            fresh.stop_owned(server);server=None
            if fresh.gpu_processes():
                raise RuntimeError('owned serving cleanup did not release GPU')
            active_update=f'update_{completed+1:03d}';update=args.output/active_update
            active_gate=None;status('full_action_update',task_id=tid)
            command=[str(PYTHON),str(HERE/'rlvr_harness_adaptation_update.py'),
                '--group',str(pending),'--adapter',str(adapter),'--optimizer',str(optimizer),
                '--output',str(update),'--lr','2e-6','--max-sequence-tokens','65536',
                '--kernel-profile','torch_segmented']
            trainer=fresh.spawn(command,args.output,active_update,source,parent['seed'])
            if trainer.wait(timeout=7200):
                raise RuntimeError('continued update failed; preserve and diagnose receipts')
            result=read_json(update/'RESULT.json');preflight=read_json(update/'PREFLIGHT.json')
            require_continued_update(result,preflight,prior_updates=completed,
                                     original_sha=old_sha,group_sha=digest(pending),
                                     maximum_updates=32 if extended else 8)
            if extended:
                require_extended_update_files(update,optimizer,group,completed+1)
            adapter,optimizer=update/'policy_adapter',update/'optimizer.pt'
            if (digest(adapter/'adapter_model.safetensors') != result['adapter_sha256']
                    or digest(optimizer) != result['optimizer_sha256']):
                raise ValueError('continued adapter/optimizer identity changed')
            completed+=1
            record_group(group,tid,'update_verified',result)
            active_gate=f'updated_canary_{completed:03d}'
            status('updated_policy_native_acceptance')
            server=serve_current(args.output/f'updated_serving_{completed:03d}')
            canary=fresh.native_gate(args.output/active_gate,tasks,source,policy,template,
                                     parent['seed']+10000*completed)
            if canary['policy_adapter_sha256'] != result['adapter_sha256']:
                raise ValueError('post-update native generation used a different adapter')
            index+=1;tid=curriculum['task_order'][index]
            status('updated_policy_rollouts',task_id=tid,group=index)
            folder=args.output/f'group_{index:03d}'
            group=fresh.collect_group(folder,tid,tasks[tid],adapter,source,policy,template,
                                       parent['seed']+100*index,600)
            pending=folder/'GROUP.json'
            record_group(group,tid,'group_invalid' if any(not e.get('valid') for e in group['episodes'])
                         else 'next_policy_rollout_verified')
            require_group(group,adapter_sha=result['adapter_sha256'],policy=policy,task_id=tid,
                          seed=parent['seed']+100*index)
            updates.append({'optimizer_updates':completed,'result_sha256':digest(update/'RESULT.json'),
                'adapter_sha256':result['adapter_sha256'],'optimizer_sha256':result['optimizer_sha256'],
                'positive_served_effect':True,'serving_receipt_sha256':digest(server.receipt_path),
                'canary_acceptance_sha256':digest(args.output/active_gate/'ACCEPTANCE.json'),
                'next_policy_group':str(pending),'next_policy_group_sha256':digest(pending)})
            write_json(args.output/'UPDATES.json',updates)
        fresh.stop_owned(server);server=None
        write_json(args.output/'RESULT.json',{'status':'PASS','completed_updates':completed,
            'new_updates':len(updates),'plan':plan,'updates':updates,
            'adapter':str(adapter),'adapter_sha256':digest(adapter/'adapter_model.safetensors'),
            'optimizer':str(optimizer),'optimizer_sha256':digest(optimizer),
            'next_policy_group':str(pending),'next_policy_group_sha256':digest(pending),
            'positive_served_effect':True,'new_adapter_used_for_next_generation':True,
            'accuracy_improvement_claimed':False,'matched_holdout_evaluation_required':True})
        status('completed')
    except BaseException as error:
        if args.output.exists():
            status('failed',error=repr(error))
        else:
            write_json(work/'QUEUE_STATUS.json',{'phase':'failed','error':repr(error),
                'observed_unix':time.time(),'gpu_job_started':False})
        raise
    finally:
        fresh.stop_owned(trainer);fresh.stop_owned(server)
        if args.output.exists():
            write_json(args.output/'TERMINAL.json',{'finished_unix':time.time()})
        if lock:lock.close()


if __name__ == '__main__':
    main()
