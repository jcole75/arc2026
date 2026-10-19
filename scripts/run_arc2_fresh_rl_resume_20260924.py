#!/usr/bin/env python3
"""Continue R66's fully recovered second update to four cumulative updates."""
from pathlib import Path
import hashlib
import json
import subprocess
import time

import run_arc2_fresh_rl_pilot_20260924 as pilot
import run_arc2_fresh_rl_recovery_20260924 as recovery
from rlvr_core import DATA, SETUP, digest, read_json, write_json
from rlvr_fresh_policy import DATA_SHA, verify_manifest

PARENT = SETUP.parent/'arc2_fresh_rl_r66_20260924'
PARENT_SHA = 'daa667cf1c7f09ac57ee050335194dd8b89b073e61c9c5aec8d9fc37422e1d72'
PARENT_SERVICE = 'arc2-fresh-rl-r66-20260924.service'
SAMPLING = pilot.SAMPLING
fresh = pilot.fresh
require_group = pilot.require_group
require_continued_update = pilot.require_continued_update


def service_state():
    value=subprocess.check_output(['systemctl','--user','show',PARENT_SERVICE,
        '-p','ActiveState','-p','ExecMainStatus'],text=True,timeout=10)
    return dict(line.split('=',1) for line in value.splitlines())


def parent_ready(state, service):
    if state.get('phase')=='failed' or service.get('ActiveState')=='failed':
        raise RuntimeError('R66 recovery failed; no additional optimizer update is admitted')
    if service.get('ActiveState')=='inactive':
        if state.get('phase')!='completed' or service.get('ExecMainStatus')!='0':
            raise RuntimeError('R66 stopped without complete recovery acceptance')
        return True
    return False


def wait_parent(work,maximum=3600):
    began=time.monotonic()
    while True:
        state=read_json(PARENT/'work/acceptance/STATUS.json');service=service_state()
        ready=parent_ready(state,service)
        write_json(work/'QUEUE_STATUS.json',{'phase':'parent_complete' if ready else 'waiting_for_r66',
            'parent_status':state,'service':service,'observed_unix':time.time(),'gpu_job_started':False,
            'target_cumulative_updates':4,'purpose':'Preserve recovered adapter and optimizer; at most two additional updates.'})
        if ready:return
        if time.monotonic()-began>maximum:raise TimeoutError('bounded R66 recovery wait expired')
        time.sleep(10)


def require_summary(result,plan):
    if (result.get('status')!='PASS' or result.get('completed_updates')!=2 or result.get('new_updates')!=0
            or result.get('recovered_pending_update')!=2 or result.get('plan')!=plan
            or result.get('positive_served_effect') is not True
            or result.get('new_adapter_used_for_next_generation') is not True
            or plan.get('mode')!='fresh_recovery' or plan.get('optimizer_updates_permitted')!=0
            or plan.get('bundle_sha256')!=PARENT_SHA or plan.get('training_sampling')!=SAMPLING
            or plan.get('dataset_manifest_sha256')!=DATA_SHA
            or plan.get('context_counter')!='chat_completion_render_v1'):
        raise ValueError('recovery has not completed the accepted second-update generation loop')


def admit_parent(tasks):
    verify_manifest(PARENT/'bundle',PARENT_SHA);root=PARENT/'work/acceptance'
    if not parent_ready(read_json(root/'STATUS.json'),service_state()):
        raise ValueError('recovery acceptance is still pending')
    result,plan=read_json(root/'RESULT.json'),read_json(root/'PLAN.json');require_summary(result,plan)
    saved=recovery.admit_failed_parent(tasks)
    for key in ['failed_parent_status_sha256','update_result_sha256','failed_group_sha256','ancestor_result_sha256']:
        if plan.get(key)!=saved[key]:raise ValueError('recovery ancestor identity changed: '+key)
    adapter,optimizer=saved['adapter'],saved['optimizer']
    if (Path(result['adapter']).resolve()!=adapter.resolve() or Path(result['optimizer']).resolve()!=optimizer.resolve()
            or result.get('adapter_sha256')!=recovery.ADAPTER_SHA or result.get('optimizer_sha256')!=recovery.OPTIMIZER_SHA
            or plan.get('initial_adapter_sha256')!=recovery.ADAPTER_SHA or plan.get('initial_optimizer_sha256')!=recovery.OPTIMIZER_SHA
            or plan.get('selection')!=saved['policy'] or plan.get('seed')!=saved['seed']
            or plan.get('curriculum_index')!=saved['index']
            or read_json(root/'CURRICULUM.json')!=saved['curriculum']
            or read_json(root/'PRESENTATION_REFERENCE.json')!=saved['template']):
        raise ValueError('recovery changed the saved optimizer, policy or curriculum')
    recovery.require_effect(root/'updated_serving',adapter,recovery.ADAPTER_SHA)
    recovery.require_native(root/'updated_canary',recovery.ADAPTER_SHA)
    render=read_json(root/'RENDER_REPLAY.json')
    original=read_json(recovery.PARENT/'work/acceptance/group_003/GROUP.json')
    expected=[]
    for episode in original['episodes']:
        for request in episode['requests']:
            ids=request['prompt_token_ids']
            expected.append({'capture':request['capture'],'prompt_tokens':len(ids),
                'prompt_token_ids_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()})
    if (render.get('status')!='PASS' or render.get('generation_requests')!=0 or render.get('requests')!=expected
            or render.get('failed_request_prompt_tokens')!=33801
            or render.get('failed_request_forwarded_output_tokens')!=31671):
        raise ValueError('recovery omitted exact completion-render replay')
    pending=root/'next_policy_group/GROUP.json'
    if Path(result['next_policy_group']).resolve()!=pending.resolve() or digest(pending)!=result['next_policy_group_sha256']:
        raise ValueError('recovered next-policy group identity changed')
    group=read_json(pending);tid=saved['curriculum']['task_order'][saved['index']]
    require_group(group,adapter_sha=recovery.ADAPTER_SHA,policy=saved['policy'],task_id=tid,
        seed=saved['seed']+100*saved['index'])
    return {**saved,'pending':pending,'parent_result_sha256':digest(root/'RESULT.json')}


def main():
    pilot.main(parent_admitter=admit_parent,initial_updates=2,parent_path=PARENT,parent_sha=PARENT_SHA,parent_waiter=wait_parent)


if __name__=='__main__':main()
