#!/usr/bin/env python3
"""Seal the 30-minute real-model solver-diff feasibility result."""
from __future__ import annotations
import hashlib, json, os, statistics, time
from pathlib import Path

from opencode_matched_time_observations import summarize_curve
from report_opencode_rescue_pair_20260915 import summarize

ROOT=Path(__file__).resolve().parents[1]
RUN_ID='opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_seed20260920_20260915_v5'
RUN=ROOT/'eval_out'/RUN_ID
PREP=ROOT/'docs/experiments/opencode_second_guess_diff_30min_v5_preparation_20260915.json'
DISPATCH=ROOT/'docs/experiments/opencode_second_guess_diff_30min_v5_dispatch_20260915.json'
PREREG=ROOT/'docs/experiments/opencode_second_guess_diff_30min_v5_preregistration_20260915.json'
OUT=ROOT/'docs/experiments/opencode_second_guess_diff_30min_v5_result_20260915.json'
OUT_MD=ROOT/'docs/experiments/opencode_second_guess_diff_30min_v5_result_20260915.md'

def read(path:Path): return json.loads(path.read_text())
def sha(path:Path)->str: return hashlib.sha256(path.read_bytes()).hexdigest()
def atomic(path:Path,text:str)->None:
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(text); os.replace(tmp,path)

def stage_usage(receipt:dict)->dict:
    stages=receipt.get('stages') or []
    stage=next((s for s in stages if s.get('name')=='second_guess_solver_diff'),None)
    usage=((stage or {}).get('model_result') or {}).get('usage') or {}
    return {'input_tokens':usage.get('input_tokens'),'output_tokens':usage.get('output_tokens'),
            'total_tokens':usage.get('total_tokens')}

def main()->None:
    if OUT.exists() or OUT_MD.exists(): raise FileExistsError('diff result already exists')
    prep,dispatch,prereg=read(PREP),read(DISPATCH),read(PREREG)
    if prep.get('run_id')!=RUN_ID or dispatch.get('run_id')!=RUN_ID or prereg.get('run_id')!=RUN_ID: raise RuntimeError('identity mismatch')
    if prereg.get('status')!='frozen_before_upload_and_start': raise RuntimeError('invalid preregistration')
    for path_text,row in prereg.get('evidence',{}).items():
        if sha(ROOT/path_text)!=row.get('sha256'): raise RuntimeError(f'preregistered evidence changed: {path_text}')
    if prep.get('query_labels_deployed') is not False or dispatch.get('query_labels_deployed') is not False:
        raise RuntimeError('label-safety receipt changed')
    raw=read(RUN/'text/pilot/records.json'); records=raw.get('records') or []
    by_task={}
    for row in records:
        tid=row.get('task_id')
        if tid and tid not in by_task: by_task[tid]=row
    receipts=[]
    for tid,row in sorted(by_task.items()):
        value=row.get('second_guess_solver_diff')
        if isinstance(value,dict): receipts.append({'task_id':tid,**value,'usage':stage_usage(row)})
    requested=[r for r in receipts if r.get('requested')]
    accepted=[r for r in requested if r.get('accepted')]
    protocol_blockers=[]
    for r in requested:
        commit=r.get('primary_commit') or {}
        started=r.get('optional_started_unix')
        if not commit or not commit.get('submission_sha256'):
            protocol_blockers.append({'task_id':r['task_id'],'reason':'missing_primary_publication'})
        elif type(started) not in (int,float) or not float(commit.get('published_unix') or 0)<float(started):
            protocol_blockers.append({'task_id':r['task_id'],'reason':'primary_not_published_before_optional'})
        if int(r.get('provider_generation_count') or 0)!=1:
            protocol_blockers.append({'task_id':r['task_id'],'reason':'provider_generation_count_not_one'})
        if int(r.get('tool_call_count') or 0)>0 and r.get('accepted'):
            protocol_blockers.append({'task_id':r['task_id'],'reason':'tool_attempt_candidate_accepted'})
        if r.get('accepted') and not r.get('on_time'):
            protocol_blockers.append({'task_id':r['task_id'],'reason':'late_candidate_accepted'})
        if r.get('accepted') and not r.get('candidate_source_unchanged'):
            protocol_blockers.append({'task_id':r['task_id'],'reason':'candidate_source_changed'})
        if r.get('accepted') and not r.get('alternative_submission_sha256'):
            protocol_blockers.append({'task_id':r['task_id'],'reason':'missing_alternative_publication'})
        if r.get('accepted') and not float(r.get('alternative_published_unix') or 0)<float(r.get('optional_deadline_unix') or 0):
            protocol_blockers.append({'task_id':r['task_id'],'reason':'alternative_not_published_before_optional_deadline'})
    reasons={}
    for r in requested:
        key='accepted' if r.get('accepted') else str(r.get('skip_reason') or 'unknown_rejection')
        reasons[key]=reasons.get(key,0)+1
    seconds=[float(r['seconds']) for r in requested if type(r.get('seconds')) in (int,float)]
    usage_totals={k:sum(int((r.get('usage') or {}).get(k) or 0) for r in requested)
                  for k in ('input_tokens','output_tokens','total_tokens')}
    budget=read(RUN/'BUDGET_RESULT.json')
    if (budget.get('status')!='infrastructure_failure'
            or budget.get('reason')!='controller_exited_without_natural_completion'
            or budget.get('terminal_marker_observed') is not True):
        raise RuntimeError('unexpected pilot termination accounting')
    run=summarize(
        RUN_ID,
        expected_query_count=63,
        allowed_nonstandard_statuses=('infrastructure_failure',),
    )
    added=run['top2_correct_outputs']-run['top1_correct_outputs']
    distinct_second=sum(bool(row.get('attempt_2') is not None and row.get('attempt_2')!=row.get('attempt_1')) for row in records)
    if protocol_blockers:
        decision='hold_protocol_invalid_do_not_interpret'
    elif len(requested)>=4 and not accepted:
        decision='reject_mechanism_no_accepted_alternatives'
    elif len(requested)>=4 and sum(int(r.get('tool_call_count') or 0)>0 for r in requested)>len(requested)/2:
        decision='reject_prompt_contract_tool_violation_rate'
    elif added>=1 and accepted:
        decision='promising_schedule_matched_fresh_run_comparison'
    elif len(requested)>=4 and len(accepted)/len(requested)>=0.5:
        decision='mechanism_viable_accuracy_value_inconclusive'
    else:
        decision='insufficient_mechanism_evidence'
    result={'schema':'opencode-second-guess-diff-30min-result-v5','status':'terminal_host_scored_mechanism_feasibility',
        'generated_unix':time.time(),'run':run,
        'termination':{
            'classification':'preregistered_rejection_boundary_stop',
            'raw_budget_status':budget.get('status'),
            'raw_budget_reason':budget.get('reason'),
            'controller_returncode':budget.get('controller_returncode'),
            'natural_completion':budget.get('natural_completion'),
            'interpretation':'Partial scored evidence retained; this is not a natural or budget-censored completion.',
        },
        'mechanism':{'returned_task_receipts':len(receipts),'requested_tasks':len(requested),'accepted_tasks':len(accepted),
            'acceptance_rate':len(accepted)/len(requested) if requested else None,'outcomes':reasons,
            'tool_violation_tasks':sum(int(r.get('tool_call_count') or 0)>0 for r in requested),
            'distinct_attempt2_output_rows':distinct_second,'extra_stage_seconds_total':sum(seconds),
            'extra_stage_seconds_median':statistics.median(seconds) if seconds else None,
            'captured_extra_stage_usage':usage_totals,'protocol_blockers':protocol_blockers,
            'primary_committed_before_optional_tasks':sum(bool(r.get('primary_commit')) for r in requested),
            'task_receipts':receipts},
        'value':{'top1_correct_outputs':run['top1_correct_outputs'],'top2_correct_outputs':run['top2_correct_outputs'],
            'incremental_top2_correct_outputs':added,'top2_correct_outputs_per_charged_hour':run['top2_correct_outputs_per_charged_hour']},
        'score_time_curve':summarize_curve(ROOT,RUN_ID),'decision':decision,'promotion_authorized':False,
        'query_labels_deployed':False,'historically_exposed':True,'independent_confirmation':False,
        'evidence':{'preparation_sha256':sha(PREP),'dispatch_sha256':sha(DISPATCH),'preregistration_sha256':sha(PREREG)},
        'limits':['This is an unpaired 30-minute mechanism test, so it cannot estimate displaced primary throughput.',
                  'Top2 minus top1 directly measures saved outputs within this run but remains a small exposed sample.',
                  'A promising mechanism requires a fresh matched control/treatment comparison.']}
    md=f'''# Solver-diff attempt-2 feasibility\n\n- Requested: **{len(requested)}** tasks; accepted: **{len(accepted)}**.\n- Distinct attempt-2 outputs: **{distinct_second}**.\n- Correct outputs: top 1 **{run['top1_correct_outputs']}/63**, top 2 **{run['top2_correct_outputs']}/63**; increment **{added:+d}**.\n- Median extra stage time: **{statistics.median(seconds) if seconds else 0:.1f}s**.\n- Protocol blockers: **{len(protocol_blockers)}**.\n- Decision: **{decision}**.\n'''
    atomic(OUT,json.dumps(result,indent=2,sort_keys=True)+'\n'); atomic(OUT_MD,md); print(OUT)

if __name__=='__main__': main()
