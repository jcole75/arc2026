#!/usr/bin/env python3
"""Recover R64's saved second update with exact rendering and no optimization."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import run_arc2_fresh_rl_pilot_20260924 as pilot
from rlvr_core import DATA, SETUP, digest, read_json, validate_data, write_json
from rlvr_fresh_policy import DATA_SHA, verify_manifest
from rlvr_policy_capture import _tokenize_request
from rlvr_serving import logprob_difference, start_pinned_server
from rlvr_training_diagnostics import group_diagnostics, summarize_groups

fresh = pilot.fresh
PARENT = SETUP.parent/'arc2_fresh_rl_r64_20260924'
PARENT_SHA = '579b5e127dac1af4335bab54394e8e1454d7c6b15e21dd8d431bfa84a24d93f5'
PARENT_SERVICE = 'arc2-fresh-rl-r64-20260924.service'
ADAPTER_SHA = 'cf2d3b6e7a68dd5546e971c151c86860f5509ce669fa52473ebd798c0b737cb8'
OPTIMIZER_SHA = '2c33dca249f87bda1c47b47c0fecd65ecf71c19acc0c143b56e200ee118b15f0'
BAD_CAPTURE = 'group_004/episode_1/capture/000009_post_2e3b96fc12'
BAD_REQUEST_SHA = '76ba2136e68fd38fa0d91173d154680a0a5a1aff884b3f6ebfda2bdbac50b8c4'


def require_failed_parent(state, service):
    if (state.get('phase') != 'failed' or state.get('completed_updates') != 2
            or state.get('active_update') != 'update_002'
            or state.get('active_gate') != 'updated_canary_002'
            or service.get('ActiveState') != 'failed' or service.get('ExecMainStatus') != '1'):
        raise ValueError('recovery requires the preserved, stopped R64 failure after update 2')


def argument(command, flag):
    if command.count(flag) != 1:
        raise ValueError('ambiguous command argument: '+flag)
    return command[command.index(flag)+1]


def require_native(root, sha):
    gate, episode = read_json(root/'ACCEPTANCE.json'), read_json(root/'EPISODE.json')
    if (gate.get('status') != 'PASS' or gate.get('query_labels_used') is not False
            or gate.get('policy_adapter_sha256') != sha or episode.get('valid') is not True
            or episode.get('policy_adapter_sha256') != sha
            or episode.get('protocol_isolation_verified') is not True
            or episode.get('second_answer_phase') is not False
            or episode.get('host_phase_receipts',{}).get('first',{}).get('metrics',{}).get('training_perfect') is not True):
        raise ValueError('recovery lacks the current adapter native verified solver')


def require_effect(root, adapter, sha):
    paths = list(root.glob('*.SERVING.json'))
    if len(paths) != 1:
        raise ValueError('ambiguous recovery serving receipt')
    served = read_json(paths[0]); identity = served['serving_adapter_identity']
    effect = read_json(paths[0].with_name(paths[0].name.replace('.SERVING.json','.ADAPTER_EFFECT.json')))
    if (served.get('profile') != 'full_support_029'
            or served.get('sampling') != pilot.SAMPLING['parameters']
            or identity.get('original_adapter_sha256') != sha
            or identity.get('adapter_config_sha256') != digest(adapter/'adapter_config.json')
            or identity.get('zero_delta') is not False
            or effect.get('activation_demonstrated') is not True
            or served.get('adapter_effect',{}).get('activation_demonstrated') is not True):
        raise ValueError('recovery lacks positive live adapter effect')
    changed = []
    for probe in effect['probes']:
        replies = probe['responses']
        repeat = logprob_difference(replies['base'],replies['base_repeat'])
        delta = logprob_difference(replies['base'],replies['adapted'])
        if (repeat != probe['base_repeat'] or delta != probe['difference']
                or repeat['maximum_common_logprob_difference'] != 0
                or repeat['top_token_set_changed'] or repeat['first_token_divergence'] is not None):
            raise ValueError('unstable repeated-base controls')
        changed.append(delta['maximum_common_logprob_difference'] > 1e-6
                       or delta['top_token_set_changed'] or delta['first_token_divergence'] is not None)
    if len(changed) != 2 or not any(changed):
        raise ValueError('no measured adapter activation')
    if digest(Path(identity['serving_adapter'])/'adapter_model.safetensors') != identity['serving_adapter_sha256']:
        raise ValueError('serving export identity changed')
    return paths[0]


def admit_failed_parent(tasks):
    verify_manifest(PARENT/'bundle',PARENT_SHA)
    root = PARENT/'work/acceptance'
    service = subprocess.check_output(['systemctl','--user','show',PARENT_SERVICE,
        '-p','ActiveState','-p','ExecMainStatus'],text=True,timeout=10)
    require_failed_parent(read_json(root/'STATUS.json'),dict(line.split('=',1) for line in service.splitlines()))
    first = pilot.admit_parent(tasks)
    plan = read_json(root/'PLAN.json')
    if (plan.get('selection') != first['policy'] or plan.get('seed') != first['seed']
            or plan.get('parent_result_sha256') != first['parent_result_sha256']
            or plan.get('initial_adapter_sha256') != digest(first['adapter']/'adapter_model.safetensors')
            or plan.get('initial_optimizer_sha256') != digest(first['optimizer'])
            or plan.get('initial_next_group_sha256') != digest(first['pending'])
            or read_json(root/'CURRICULUM.json') != first['curriculum']
            or read_json(root/'PRESENTATION_REFERENCE.json') != first['template']):
        raise ValueError('R64 ancestor, optimizer, or effective policy changed')
    update = root/'update_002'; command = read_json(root/'update_002.command.json')
    for flag,path in [('--adapter',first['adapter']),('--optimizer',first['optimizer']),
                      ('--output',update),('--group',root/'group_003/GROUP.json')]:
        if Path(argument(command,flag)).resolve() != path.resolve():
            raise ValueError('R64 update command changed: '+flag)
    group = read_json(root/'group_003/GROUP.json'); tid = group['identity']['task_id']
    index = first['curriculum']['task_order'].index(tid)
    pilot.require_group(group,adapter_sha=digest(first['adapter']/'adapter_model.safetensors'),
        policy=first['policy'],task_id=tid,seed=first['seed']+100*index)
    result = read_json(update/'RESULT.json')
    pilot.require_continued_update(result,read_json(update/'PREFLIGHT.json'),prior_updates=1,
        original_sha=digest(first['adapter']/'adapter_model.safetensors'),group_sha=digest(root/'group_003/GROUP.json'))
    adapter, optimizer = update/'policy_adapter', update/'optimizer.pt'
    if (result['adapter_sha256'] != ADAPTER_SHA or digest(adapter/'adapter_model.safetensors') != ADAPTER_SHA
            or result['optimizer_sha256'] != OPTIMIZER_SHA or digest(optimizer) != OPTIMIZER_SHA):
        raise ValueError('saved second adapter or optimizer identity changed')
    require_effect(root/'updated_serving_002',adapter,ADAPTER_SHA)
    require_native(root/'updated_canary_002',ADAPTER_SHA)
    failed = read_json(root/'group_004/GROUP.json')
    bad = root/BAD_CAPTURE
    errors = [e for e in failed['episodes'] if e.get('valid') is not True]
    if (failed.get('valid_siblings') != 3 or len(errors) != 1
            or errors[0].get('episode_id') != 'episode_1'
            or errors[0].get('error') != "ValueError('evaluation model endpoint returned HTTP 400')"
            or failed['identity']['policy_sha256'] != ADAPTER_SHA
            or failed['identity']['task_id'] != first['curriculum']['task_order'][index+1]
            or read_json(bad/'result.json').get('upstream_status') != 400
            or digest(bad/'forwarded_request.body') != BAD_REQUEST_SHA
            or "maximum context length is 65536" not in (bad/'response.body').read_text()):
        raise ValueError('R64 failure differs from the diagnosed context-count mismatch')
    return {**first,'adapter':adapter,'optimizer':optimizer,'index':index+1,
        'failed_parent_status_sha256':digest(root/'STATUS.json'),
        'update_result_sha256':digest(update/'RESULT.json'),
        'failed_group_sha256':digest(root/'group_004/GROUP.json'),
        'ancestor_result_sha256':first['parent_result_sha256']}


def render_replay(output):
    """CPU endpoint checks only: never replay old trajectories as GPU generation."""
    root=PARENT/'work/acceptance'; group=read_json(root/'group_003/GROUP.json'); rows=[]
    for episode in group['episodes']:
        for request in episode['requests']:
            original=read_json(Path(request['capture'])/'forwarded_request.body')
            count,limit,sha=_tokenize_request(original,port=18081)
            actual=request['prompt_token_ids']
            actual_sha=hashlib.sha256(json.dumps(actual,separators=(',',':')).encode()).hexdigest()
            if count != len(actual) or sha != actual_sha or limit != 65536:
                raise ValueError('completion renderer differs from previously captured exact prompt IDs')
            rows.append({'capture':request['capture'],'prompt_tokens':count,'prompt_token_ids_sha256':sha})
    bad=read_json(root/BAD_CAPTURE/'forwarded_request.body')
    count,limit,sha=_tokenize_request(bad,port=18081)
    if count != 33801 or limit != 65536:
        raise ValueError('failed-request completion render differs from preserved CPU diagnosis')
    receipt={'status':'PASS','generation_requests':0,'requests':rows,'failed_request_prompt_tokens':count,
        'failed_request_forwarded_output_tokens':min(bad['max_tokens'],limit-count-64,32768),
        'failed_request_prompt_token_ids_sha256':sha,'method':'chat_completion_render_v1'}
    write_json(output/'RENDER_REPLAY.json',receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args();verify_manifest(args.bundle)
    source=args.bundle.resolve()/'harness';fresh.validate_evaluation_source(source)
    if digest(DATA/'MANIFEST.json') != DATA_SHA:raise ValueError('dataset changed')
    tasks=validate_data();parent=admit_failed_parent(tasks)
    if args.preflight_only:
        print(json.dumps({'status':'CPU_PREFLIGHT_PASS','bundle_sha256':digest(args.bundle/'SHA256SUMS'),
            'eligible_tasks':len(tasks),'adapter_sha256':ADAPTER_SHA,'optimizer_sha256':OPTIMIZER_SHA,
            'optimizer_updates_permitted':0,'native_recovery_accepted':False}));return
    server=lock=None;began=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=False)
    def status(phase,**extra):
        write_json(args.output/'STATUS.json',{'phase':phase,'observed_unix':time.time(),
            'elapsed_seconds':time.monotonic()-began,'completed_updates':2,'active_gate':'updated_canary',**extra})
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('terminated')))
    try:
        lock=(SETUP/'gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if fresh.gpu_processes():raise RuntimeError('another workload owns the GPU')
        policy=parent['policy'];adapter=parent['adapter'];optimizer=parent['optimizer']
        plan={'mode':'fresh_recovery','initial_updates':2,'target_updates':2,'optimizer_updates_permitted':0,
            'selection':policy,'training_sampling':pilot.SAMPLING,'dataset_manifest_sha256':DATA_SHA,
            'bundle_sha256':digest(args.bundle/'SHA256SUMS'),'parent_run':str(PARENT),'parent_bundle_sha256':PARENT_SHA,
            'failed_parent_status_sha256':parent['failed_parent_status_sha256'],
            'update_result_sha256':parent['update_result_sha256'],'failed_group_sha256':parent['failed_group_sha256'],
            'ancestor_result_sha256':parent['ancestor_result_sha256'],'initial_adapter_sha256':ADAPTER_SHA,
            'initial_optimizer_sha256':OPTIMIZER_SHA,'seed':parent['seed'],'curriculum_index':parent['index'],
            'seconds_per_group':600,'siblings':4,'context_counter':'chat_completion_render_v1',
            'accuracy_improvement_claimed':False,'after_completion':'Continue saved optimizer to four cumulative updates, then fresh matched holdout30.'}
        write_json(args.output/'PLAN.json',plan);write_json(args.output/'CURRICULUM.json',parent['curriculum'])
        write_json(args.output/'PRESENTATION_REFERENCE.json',parent['template'])
        write_json(args.output/'DISPATCH_RECEIPT.json',{'observed_unix':time.time(),'gpu_free':True,
            'exclusive_lock':str(SETUP/'gpu.lock'),'optimizer_updates_permitted':0})
        os.environ['ARC2_RLVR_TRAINING_SAMPLING']='full_support';os.environ['ARC2_EVAL_SYSTEM_DATE']=policy['system_date']
        folder=args.output/'updated_serving';folder.mkdir();status('updated_policy_native_acceptance')
        server=start_pinned_server(folder,fresh.MODEL,SETUP/'reference-tokenizer',adapter,
            fresh.BASE_MODEL_ID,fresh.HARNESS_MODEL_ID,4,fresh.spawn,source,fresh.wait_ready,profile='full_support_029')
        os.environ['ARC2_RLVR_SERVING_RECEIPT']=str(server.receipt_path.resolve())
        require_effect(folder,adapter,ADAPTER_SHA)
        render_replay(args.output)
        fresh.native_gate(args.output/'updated_canary',tasks,source,policy,parent['template'],parent['seed']+20000)
        require_native(args.output/'updated_canary',ADAPTER_SHA)
        tid=parent['curriculum']['task_order'][parent['index']]
        status('updated_policy_rollouts',task_id=tid,group=parent['index'])
        group=fresh.collect_group(args.output/'next_policy_group',tid,tasks[tid],adapter,source,policy,
            parent['template'],parent['seed']+100*parent['index'],600)
        metadata=next(row for row in parent['curriculum']['rows'] if row['task_id']==tid)
        rows=[group_diagnostics(group,metadata,'recovery_group')]
        write_json(args.output/'GROUP_DIAGNOSTICS.json',rows);write_json(args.output/'TRAINING_DIAGNOSTICS.json',summarize_groups(rows))
        pilot.require_group(group,adapter_sha=ADAPTER_SHA,policy=policy,task_id=tid,seed=parent['seed']+100*parent['index'])
        fresh.stop_owned(server);server=None
        if digest(adapter/'adapter_model.safetensors') != ADAPTER_SHA or digest(optimizer) != OPTIMIZER_SHA:
            raise ValueError('recovery mutated its saved adapter or optimizer')
        write_json(args.output/'RESULT.json',{'status':'PASS','plan':plan,'completed_updates':2,'new_updates':0,
            'recovered_pending_update':2,'adapter':str(adapter),'adapter_sha256':ADAPTER_SHA,
            'optimizer':str(optimizer),'optimizer_sha256':OPTIMIZER_SHA,
            'positive_served_effect':True,'new_adapter_used_for_next_generation':True,
            'next_policy_group':str(args.output/'next_policy_group/GROUP.json'),
            'next_policy_group_sha256':digest(args.output/'next_policy_group/GROUP.json'),
            'accuracy_improvement_claimed':False})
        status('completed')
    except BaseException as error:
        status('failed',error=repr(error));raise
    finally:
        fresh.stop_owned(server)
        write_json(args.output/'TERMINAL.json',{'finished_unix':time.time()})
        if lock is not None:lock.close()


if __name__=='__main__':main()
