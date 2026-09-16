#!/usr/bin/env python3
"""Seal the v6 candidate-bound verifier-receipt mechanism screen."""
from __future__ import annotations
import json,time
from pathlib import Path
from report_opencode_rescue_pair_20260915 import read,sha,summarize
from audit_opencode_rescue_duplicate_verifier_20260915 import audit as audit_duplicate_verifier
ROOT=Path(__file__).resolve().parents[1]
CONTROL='opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_control_seed20260919_20260915_v6'
TREATMENT='opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_treatment_seed20260919_20260915_v6'
OUT=ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_result_20260915.json'
NOTE=ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_result_20260915.md'

def find_delivery(value):
 if isinstance(value,dict):
  if {'eligible','delivered','reason'} <= set(value) and ('candidate_source_sha256' in value or value.get('reason') in {'disabled','missing'}):return value
  for child in value.values():
   found=find_delivery(child)
   if found is not None:return found
 if isinstance(value,list):
  for child in value:
   found=find_delivery(child)
   if found is not None:return found
 return None

def delivery_funnel(run_id):
 payload=read(ROOT/'eval_out'/run_id/'text/pilot/records.json');by_task={}
 for row in payload.get('records') or []:by_task.setdefault(str(row.get('task_id')),row)
 decisions=[]
 for task_id,row in sorted(by_task.items()):
  d=find_delivery(row)
  if d is not None:decisions.append({'task_id':task_id,**d})
 reasons={}
 for row in decisions:reasons[row.get('reason')]=reasons.get(row.get('reason'),0)+1
 return {'returned_tasks':len(by_task),'tasks_with_delivery_decision':len(decisions),'eligible_tasks':sum(x.get('eligible') is True for x in decisions),'delivered_tasks':sum(x.get('delivered') is True for x in decisions),'reasons':reasons,'task_decisions':decisions}

def main():
 if OUT.exists() or NOTE.exists():raise FileExistsError(OUT if OUT.exists() else NOTE)
 prep=read(ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_preparation_20260915.json');pre=read(ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_preregistration_20260915.json');dispatch=read(ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_dispatch_20260915.json')
 if pre.get('status')!='frozen_before_upload_dispatch_or_scoring' or dispatch.get('status')!='matched_pair_queued_control_running_or_starting_treatment_waiting':raise RuntimeError('pair freeze/dispatch evidence changed')
 control=summarize(CONTROL,expected_query_count=49);treatment=summarize(TREATMENT,expected_query_count=49)
 if control['panel_sha256']!=treatment['panel_sha256']:raise RuntimeError('panel mismatch')
 control['deployment_equivalent_seconds']=3600.0; treatment['deployment_equivalent_seconds']=3600.0
 control['top2_correct_outputs_per_deployment_equivalent_hour']=control['top2_correct_outputs'];treatment['top2_correct_outputs_per_deployment_equivalent_hour']=treatment['top2_correct_outputs']
 contrib=[]
 for task_id in sorted(control['task_rows']):
  c,t=control['task_rows'][task_id],treatment['task_rows'][task_id]
  delta=int(t.get('top2_hits') or 0)-int(c.get('top2_hits') or 0)
  if delta:contrib.append({'task_id':task_id,'treatment_minus_control_top2_correct_outputs':delta,'query_count':int(c['query_count'])})
 largest=max((abs(x['treatment_minus_control_top2_correct_outputs']) for x in contrib),default=0)
 delta=treatment['top2_correct_outputs']-control['top2_correct_outputs']
 mechanism_audit={
  'control':audit_duplicate_verifier(ROOT,(CONTROL,)),
  'treatment':audit_duplicate_verifier(ROOT,(TREATMENT,)),
 }
 receipt_funnel={'control':delivery_funnel(CONTROL),'treatment':delivery_funnel(TREATMENT)}
 mechanism_demonstrated=bool(
  receipt_funnel['treatment']['delivered_tasks'] > 0
  and mechanism_audit['treatment']['first_action_reran_tests']
      < mechanism_audit['control']['first_action_reran_tests']
 )
 replication_gate=bool(delta > 0 and mechanism_demonstrated)
 result={'schema':'opencode-c15-first-candidate-receipt-pair-v6-result-v1','status':'terminal_host_scored_exposed_mechanism_screen','generated_unix':time.time(),'comparison':'candidate-bound verifier receipt treatment minus control','control':control,'treatment':treatment,'delta':{'top2_correct_outputs':delta,'top1_correct_outputs':treatment['top1_correct_outputs']-control['top1_correct_outputs'],'official_top2_points':treatment['official_top2_points']-control['official_top2_points'],'complete_tasks':treatment['complete_tasks']-control['complete_tasks'],'warm_top2_outputs_per_hour':treatment['top2_correct_outputs_per_charged_hour']-control['top2_correct_outputs_per_charged_hour'],'deployment_equivalent_top2_outputs_per_hour':delta},'receipt_funnel':receipt_funnel,'duplicate_verifier_audit':mechanism_audit,'mechanism_demonstrated_on_block':mechanism_demonstrated,'conditional_replication_gate_passed':replication_gate,'task_contributions':contrib,'largest_absolute_task_output_contribution':largest,'sensitivity_without_largest_contributor':(delta-largest if delta>0 else delta+largest if delta<0 else 0),'observed_block_objective_falsifier_triggered':delta<=0,'decision':('dispatch_prepared_reverse_order_replication' if replication_gate else 'do_not_dispatch_conditional_replication'),'query_labels_deployed':False,'promotion_authorized':False,'evidence':{'preparation_sha256':sha(ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_preparation_20260915.json'),'preregistration_sha256':sha(ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_preregistration_20260915.json'),'dispatch_sha256':sha(ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_dispatch_20260915.json')},'limits':['One paired seed on an exposed development panel.','The warm endpoint was reused; each arm debited the frozen median cold-start and cleanup calibration to a 3600-second deployment-equivalent budget.','The model server remained running, so physical resource-release time is null and this is not a physical cold-run completion claim.','A favorable single pair cannot promote the mechanism.','Event logs are not mirrored with scratch workspaces; the duplicate-verifier audit therefore uses recorded repair tool traces and does not claim full-response equivalence where event evidence is absent.']}
 OUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 NOTE.write_text('# Candidate-bound verifier receipt: v6 matched result\n\n'+f"- Control: **{control['top2_correct_outputs']}/49** top-2 outputs; {control['complete_tasks']}/30 tasks complete.\n"+f"- Treatment: **{treatment['top2_correct_outputs']}/49** top-2 outputs; {treatment['complete_tasks']}/30 tasks complete.\n"+f"- Treatment minus control: **{delta:+d} outputs per deployment-equivalent hour**.\n"+f"- Receipt mechanism demonstrated on this block: **{mechanism_demonstrated}**.\n"+f"- Decision: `{result['decision']}`.\n\nThis is one exposed-panel paired seed; query labels stayed host-only and no promotion is authorized.\n")
 print(OUT)
if __name__=='__main__':main()
