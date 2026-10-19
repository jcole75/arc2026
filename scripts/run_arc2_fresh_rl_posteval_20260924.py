#!/usr/bin/env python3
"""A new bounded pilot after assessing the complete R69 two-update comparison."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess

import run_arc2_fresh_rl_two_update_evaluation_20260924 as evaluation
import run_arc2_fresh_rl_pilot_20260924 as pilot
from rlvr_core import DATA, SETUP, digest, read_json, validate_development
from rlvr_eval_policy import POLICY, audit_evaluation_capture, audit_evaluation_records
from rlvr_fresh_policy import DATA_SHA, verify_manifest

PARENT = SETUP.parent/'arc2_fresh_rl_eval_r69_20260924'
PARENT_SHA = 'c0505baad5b18322e3e3ff929ebc7f161be9ec8171eb4adc5a67196b1842fca8'
RESULT_SHA = 'dae7380fa5b3873c63879e93fb222bd2e6375a8fb1727d42dce502ce79b632f6'
SCORE_SHA = {'trained':'c01080be17f8aceb82987e7782df9875f83efd708ec370f8e87f41eecb3f70e0',
             'base':'c76282e8965a50090ff1becbd0481b6f6575f95f86e72017daf60387479a2433'}
PARENT_SERVICE = 'arc2-fresh-rl-eval-r69-20260924.service'


def service_state():
    value=subprocess.check_output(['systemctl','--user','show',PARENT_SERVICE,
        '-p','ActiveState','-p','ExecMainStatus'],text=True,timeout=10)
    return dict(line.split('=',1) for line in value.splitlines())


def require_summary(result, plan, state, service, panel):
    """Reject partial/failed comparisons, incomplete coverage and stale base controls."""
    if (state.get('phase')!='completed' or service.get('ActiveState')!='inactive'
            or service.get('ExecMainStatus')!='0' or result.get('status')!='complete'
            or result.get('plan')!=plan or plan.get('comparison')!='fresh_rl_two'
            or plan.get('accepted_update_count')!=2 or plan.get('bundle_sha256')!=PARENT_SHA
            or plan.get('dataset_sha256')!=DATA_SHA or plan.get('policy')!=POLICY
            or plan.get('reused_control') is not False or plan.get('optimizer_updates_permitted')!=0
            or plan.get('maximum_seconds_per_arm')!=3600 or plan.get('concurrency')!=15
            or plan.get('seed')!=2026092301 or plan.get('system_prompt_date_iso')!='2026-09-24'
            or plan.get('arm_model_routes')!=evaluation.ARM_ROUTES
            or plan.get('presentation_by_arm')!={'base':'external','trained':'external'}
            or plan.get('second_answer_by_arm')!={'base':False,'trained':False}
            or plan.get('lora_enabled_in_both_arms') is not True):
        raise ValueError('R69 requires completed fresh matched two-update acceptance')
    expected={(tid,i) for tid,task in panel.items() for i in range(len(task['test']))}
    if len(panel)!=30 or len(expected)!=50:
        raise ValueError('assessment requires the existing holdout30/50 panel')
    if set(result.get('arms',{}))!={'base','trained'}:
        raise ValueError('both completed arms are required')
    for name,arm in result['arms'].items():
        score,execution,capture=arm['score'],arm['execution'],arm['capture']
        rows=score['rows'];keys=[(row['task_id'],row['test_index']) for row in rows]
        seconds,rate=score['charged_seconds'],score['correct_outputs_per_hour']
        if (len(keys)!=50 or set(keys)!=expected or score['task_count']!=30
                or score['total_outputs']!=50 or not math.isfinite(seconds) or not 0<seconds<=3600
                or not math.isfinite(rate) or abs(rate-score['correct_top2']*3600/seconds)>1e-7
                or execution.get('valid') is not True or capture.get('valid') is not True
                or capture.get('model_ids')!=[evaluation.ARM_ROUTES[name]]):
            raise ValueError('arm lacks complete, correctly charged execution: '+name)
        for key in ('top1','top2'):
            if any(type(row[key]) is not bool for row in rows) or sum(row[key] for row in rows)!=score['correct_'+key]:
                raise ValueError('exact score differs from unique output rows')
        for source in (score,execution['coverage']):
            if (source['returned_outputs']!=50 or source['model_attempted_outputs']!=50
                    or source['execution_error_outputs'] or source['deadline_skipped_outputs']
                    or source['pending_outputs'] or source['not_model_attempted_outputs']):
                raise ValueError('incomplete or infrastructure-invalid evaluation coverage')
    paired={k:[list(row) for row in v] for k,v in evaluation.require_pair(result['arms'],panel).items()}
    if any(result.get(k)!=v for k,v in paired.items()):
        raise ValueError('paired gains/losses disagree with final output rows')
    return {**paired,'scores':{name:{k:arm['score'][k] for k in (
        'correct_top1','correct_top2','total_outputs','charged_seconds','correct_outputs_per_hour',
        'model_attempted_outputs','returned_outputs','solver_written_outputs','training_verified_outputs',
        'execution_error_outputs','deadline_skipped_outputs','tokens')} for name,arm in result['arms'].items()}}


def review_evaluation(identity):
    """CPU-only independent replay of completed evaluation receipts and HTTP policy."""
    verify_manifest(PARENT/'bundle',PARENT_SHA)
    root=PARENT/'work/compare'
    if digest(root/'RESULT.json')!=RESULT_SHA:
        raise ValueError('completed R69 result identity changed')
    result,plan,state=(read_json(root/name) for name in ('RESULT.json','PLAN.json','STATUS.json'))
    terminal=read_json(root/'TERMINAL.json')
    if terminal.get('finished_unix',0)<state.get('observed_unix',0):
        raise ValueError('comparison lacks terminal cleanup receipt')
    _,panel,_=validate_development(DATA)
    summary=require_summary(result,plan,state,service_state(),panel)
    if plan['candidate_identity']!=identity:
        raise ValueError('completed evaluation used a different accepted candidate')
    audits={}
    for name,route in evaluation.ARM_ROUTES.items():
        folder=root/name;arm=result['arms'][name]
        if digest(folder/'SCORE.json')!=SCORE_SHA[name] or read_json(folder/'SCORE.json')!=arm['score']:
            raise ValueError('final charged arm score changed')
        if read_json(folder/'CANDIDATE_IDENTITY.json')!=identity:
            raise ValueError('per-arm candidate identity changed')
        effect=read_json(folder/'ADAPTER_EFFECT.json');native=read_json(folder/'ACCEPTANCE.json')
        if (effect.get('status')!='PASS' or effect.get('activation_demonstrated') is not True
                or native.get('status')!='PASS' or native.get('scored_efficacy') is not False
                or not native['score']['solver_written_outputs'] or not native['score']['training_verified_outputs']):
            raise ValueError('completed arm lacks adapter effect or native solver acceptance')
        records=read_json(folder/'eval/records.json')['records']
        execution=audit_evaluation_records(panel,records)
        capture=audit_evaluation_capture(folder/'eval/capture')
        if (execution!=arm['execution'] or capture!=arm['capture']
                or read_json(folder/'eval/EXECUTION_INTEGRITY.json')!=execution
                or read_json(folder/'eval/TOOL_INTEGRITY.json')!=capture):
            raise ValueError('final execution/capture replay differs from recorded evaluation')
        presentation=read_json(folder/'eval/PRESENTATION_INTEGRITY.json')
        if presentation.get('valid') is not True or presentation.get('presentation')!='external':
            raise ValueError('presentation acceptance is missing')
        request_count=0
        for path in (folder/'eval/capture').glob('*/forwarded_request.body'):
            request=read_json(path)
            if request.get('model')!=route or any(request.get(k)!=v for k,v in POLICY['sampling'].items()):
                raise ValueError('actual forwarded request used a different route or sampling')
            if request.get('seed')!=2026092301:
                raise ValueError('actual forwarded request seed changed')
            request_count+=1
        audits[name]={'forwarded_generation_requests':request_count,
            'complete_model_requests':capture['complete_model_requests'],
            'incomplete_model_requests':capture['incomplete_model_requests'],
            'initial_requests':presentation['initial_requests'],'score_sha256':SCORE_SHA[name]}
    evaluation.candidate_unchanged(identity)
    return {'run':str(PARENT),'result_sha256':RESULT_SHA,'status':'ASSESSED',**summary,
        'audits':audits,'generation_requests_during_review':0,'adapter_promoted':False,
        'decision':'Base remains selected: 11/50 versus 10/50 after two updates. No improvement demonstrated. '
        'A new pilot may seek at most two more accepted updates from the next balanced curriculum tasks, '
        'with the unchanged four-group bound per update. R67 remains stopped and immutable.'}


def admit_parent(tasks):
    identity,policy,template=evaluation.admit_parent(tasks)
    assessment=review_evaluation(identity)
    ancestor=evaluation.pilot.admit_parent(tasks)
    old_groups=[read_json(Path(row['path'])) for row in identity['skipped_groups']]
    start=ancestor['index']+len(old_groups)
    expected=ancestor['curriculum']['task_order'][ancestor['index']:start]
    if (len(old_groups)!=4 or start!=8 or [g['identity']['task_id'] for g in old_groups]!=expected
            or policy!=ancestor['policy'] or template!=ancestor['template']):
        raise ValueError('new pilot must start after the four retained skipped groups')
    return {**ancestor,'pending':None,'index':start,'parent_result_sha256':RESULT_SHA,
            'assessed_evaluation':assessment}


def main():
    pilot.main(parent_admitter=admit_parent,initial_updates=2,parent_path=PARENT,
               parent_sha=PARENT_SHA,fresh_initial_group=True)


if __name__=='__main__':main()
