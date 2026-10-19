#!/usr/bin/env python3
"""Admit a new accepted14-to-32 segment after R75 exhausted update15 candidates."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import run_arc2_fresh_rl_segment_r76_20260925 as segment
from rlvr_core import SETUP, digest, read_json, validate_data
from rlvr_fresh_policy import DATA_SHA, verify_manifest
from rlvr_harness_reward import has_learning_signal

PARENT = SETUP.parent/'arc2_fresh_rl_r75_20260925_prepared'
ROOT = PARENT/'work/acceptance'
ACCEPTED = SETUP.parent/'arc2_fresh_rl_r74_20260925_prepared/work/acceptance'
PARENT_SHA = '88e94b1bd790c424dc6501bb5a94956811ebd006b567e5f84329d5121d30be48'
STOP_REVIEW_SHA = '1ea97f8e936b90e81c587183b66c721c83d45a362c3765c68c3e2749227c0e19'
STATUS_SHA = '91a950f3958b12ee29a3b6000fef026b60e40281303735d24853310c9f88addd'
PLAN_SHA = 'c1fa1e00356d2a6418885ead94d38d313d817570da711055950efd9c3ad5a63e'
CURRICULUM_SHA = 'd8471ef9720e75e370f38cfbe2c3ad923692e574d5e2a942b98d9eea3b7e90a7'
TEMPLATE_SHA = 'e6172f1c11683b21e7440d31c410f693ef6d9fb36b01d532ef3711c1af18cc3d'
DIAGNOSTICS_SHA = '1e774617b457081f183f5d00140bf5659e73793aa3b399a1d2e0d30e28bec3ff'
GROUP34_SHA = '28ea275847a11842c5a3f9389711714a9304ff1f6a959e12660509e339694b79'
GROUP35_SHA = '229d4faefb378144b7ee604362c82eb06a6295643a7e8e7410ce53d322086be3'
UPDATES14_SHA = '95308913b2e9cb72f054a967b2bbead5ef707eb8aceea1d7d2936d0ac30af8f5'
RESULT14_SHA = '2552dbebc0c0faf618115d1c9e2e1303488ca894eeb7a16c65ba00ef11d89b88'
ADAPTER14_SHA = '8d95b2fc2ec39bc958cfd539ba3780e1e6a26b30a58e1674d67986d903469aeb'
OPTIMIZER14_SHA = '41c2e1f874c1f4d01019e755fd6a759fb5305d0974d9102a2130f8c5f327ae32'

CONTRACT = {
    'name':'fresh_rl_post_bounded_no_signal_segment_v2',
    'initial_cumulative_updates':14,
    'target_cumulative_updates':32,
    'overall_authorized_ceiling':64,
    'fresh_initial_group_index':36,
    'exhausted_previous_candidate_groups':[32,33,34,35],
    'max_groups_per_update':4,
    'seconds_per_group':600,
    'gradient_window':65536,
    'kernel_profile':'torch_segmented',
    'update_watchdog_seconds':7200,
    'no_intermediate_matched_holdout':True,
    'next_full_comparison_after_cumulative_updates':32,
    'segment_runtime_cap_seconds':345600,
}


def service_state() -> dict[str,str]:
    output=subprocess.check_output(['systemctl','--user','show',
        'arc2-fresh-rl-r75-20260925.service','-p','ActiveState','-p','Result',
        '-p','ExecMainStatus','-p','MainPID'],text=True,timeout=10)
    return dict(line.split('=',1) for line in output.splitlines())


def require_hash(path:Path,expected:str) -> None:
    if digest(path)!=expected:
        raise ValueError(f'parent evidence changed: {path}')


def admit_parent(tasks:dict) -> dict:
    verify_manifest(PARENT/'bundle',PARENT_SHA)
    require_hash(PARENT/'R75_BOUNDED_NO_SIGNAL_STOP_REVIEW_20260925.json',STOP_REVIEW_SHA)
    for rel,sha in (
        ('STATUS.json',STATUS_SHA),('PLAN.json',PLAN_SHA),
        ('CURRICULUM.json',CURRICULUM_SHA),
        ('PRESENTATION_REFERENCE.json',TEMPLATE_SHA),
        ('GROUP_DIAGNOSTICS.json',DIAGNOSTICS_SHA),
        ('group_034/GROUP.json',GROUP34_SHA),('group_035/GROUP.json',GROUP35_SHA),
    ):
        require_hash(ROOT/rel,sha)
    for rel,sha in (
        ('UPDATES.json',UPDATES14_SHA),('update_014/RESULT.json',RESULT14_SHA),
        ('update_014/policy_adapter/adapter_model.safetensors',ADAPTER14_SHA),
        ('update_014/optimizer.pt',OPTIMIZER14_SHA),
    ):
        require_hash(ACCEPTED/rel,sha)
    if service_state()!={'MainPID':'0','Result':'exit-code',
                         'ExecMainStatus':'1','ActiveState':'failed'}:
        raise ValueError('R75 did not exit in its reviewed bounded-stop state')
    status,plan=read_json(ROOT/'STATUS.json'),read_json(ROOT/'PLAN.json')
    if (status.get('phase')!='failed' or status.get('completed_updates')!=14
            or 'bounded groups produced no quality contrast' not in status.get('error','')
            or plan.get('initial_updates')!=14 or plan.get('target_updates')!=32
            or plan.get('dataset_manifest_sha256')!=DATA_SHA):
        raise ValueError('R75 stopped status or plan changed')
    if (ROOT/'update_015').exists() or (ROOT/'UPDATES.json').exists() or (ROOT/'RESULT.json').exists():
        raise ValueError('R75 unexpectedly saved update15 or completed')
    stop=read_json(PARENT/'R75_BOUNDED_NO_SIGNAL_STOP_REVIEW_20260925.json')
    if (stop.get('status')!='PASS_R75_BOUNDED_NO_SIGNAL_STOP_REVIEW'
            or stop.get('accepted_updates')!=14 or stop.get('saved_optimizer_steps')!=14
            or [x.get('index') for x in stop.get('group_rows',[])]!=[32,33,34,35]
            or stop.get('status_sha256')!=STATUS_SHA
            or stop.get('r74_updates_sha256')!=UPDATES14_SHA):
        raise ValueError('R75 independent stop review changed')
    for row in stop['group_rows']:
        group_root=ACCEPTED if row['index']<34 else ROOT
        path=group_root/f"group_{row['index']:03d}/GROUP.json"
        require_hash(path,row['group_sha256'])
        if has_learning_signal(read_json(path)['episodes']):
            raise ValueError('consumed group has useful quality contrast')
    curriculum=read_json(ROOT/'CURRICULUM.json')
    if (len(curriculum['task_order'])!=1089
            or curriculum['task_order'][34:36]!=['35ab12c3','56dc2b01']
            or 36+4*(32-14)>=len(curriculum['task_order'])
            or len(tasks)!=1090):
        raise ValueError('R76 would replay or exhaust the one-pass curriculum')
    return {'adapter':ACCEPTED/'update_014/policy_adapter',
        'optimizer':ACCEPTED/'update_014/optimizer.pt',
        'pending':None,'index':36,'policy':plan['selection'],
        'template':read_json(ROOT/'PRESENTATION_REFERENCE.json'),
        'curriculum':curriculum,'seed':curriculum['seed'],
        'parent_result_sha256':RESULT14_SHA,
        'evaluation_cadence':plan['evaluation_cadence'],
        'assessed_evaluation':plan['assessed_evaluation'],
        'extended_contract':CONTRACT,'bounded_predecessor_stop':True}


def parent_waiter(_work:Path) -> None:
    if service_state().get('ActiveState')!='failed':
        raise ValueError('R75 service state changed')


def main() -> None:
    if '--preflight-only' in sys.argv:
        parent=admit_parent(validate_data())
        print(json.dumps({'status':'R76_PARENT_ADMITTED_CPU_ONLY',
            'initial_updates':14,'target_updates':32,'fresh_group':parent['index'],
            'adapter_sha256':ADAPTER14_SHA,'optimizer_sha256':OPTIMIZER14_SHA,
            'generation_requests':0,'optimizer_operations':0}))
    segment.main(parent_admitter=admit_parent,initial_updates=14,
        target_updates=32,fresh_initial_group=True,
        parent_path=PARENT,parent_sha=PARENT_SHA,
        parent_waiter=parent_waiter,extended_contract=CONTRACT)


if __name__=='__main__':
    main()
