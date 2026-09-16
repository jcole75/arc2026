#!/usr/bin/env python3
"""Upload and queue the frozen v6 verifier-receipt matched pair."""
from __future__ import annotations
import hashlib,json,os,shlex,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HOST='ubuntu@192.222.56.189'; KEY='/home/jcole75/.ssh/tpu_key'
SSH=['ssh','-i',KEY,'-o','BatchMode=yes','-o','ConnectTimeout=8',HOST]
REMOTE_ROOT='/lambda/nfs/east-3/arc2026-drm/runs'
PREP=ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_preparation_20260915.json'
PREREG=ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_preregistration_20260915.json'
GATE=ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_v6_integration_gate_20260915.json'
SERVER=ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_v6_running_server_identity_20260915.json'
RECON=ROOT/'docs/experiments/opencode_next_mechanism_pro_review_reconciliation_v2_20260915.json'
RECEIPT=ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_dispatch_20260915.json'
STATUS=ROOT/'eval_out/opencode_c15_first_candidate_receipt_pair_v6_dispatch_status.json'
UNITS={'control':'arc-c15-receipt-control-s19-v6','treatment':'arc-c15-receipt-treatment-s19-v6'}
INITIAL_PREDECESSOR='opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260919_20260915_v1'

def sha(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p:Path)->dict:
 d=json.loads(p.read_text());
 if not isinstance(d,dict):raise RuntimeError(p)
 return d
def remote(*argv:str)->str:
 return subprocess.check_output([*SSH,shlex.join(argv)],text=True,timeout=60).strip()
def write(path:Path,value:dict):
 path.parent.mkdir(parents=True,exist_ok=True); q=path.with_suffix(path.suffix+'.tmp'); q.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n'); os.replace(q,path)
def status(value:str,**extra):write(STATUS,{'schema':'opencode-c15-first-candidate-receipt-pair-v6-dispatch-status-v1','status':value,'updated_unix':time.time(),**extra})

def validate()->tuple[dict,dict]:
 prep,pre=read(PREP),read(PREREG)
 if prep.get('schema')!='opencode-c15-first-candidate-receipt-pair-preparation-v6' or prep.get('status')!='prepared_locally_not_uploaded_not_queued_not_scored':raise RuntimeError('preparation changed')
 if pre.get('status')!='frozen_before_upload_dispatch_or_scoring' or pre.get('order')!=['control','treatment'] or pre.get('query_labels_deployed') is not False:raise RuntimeError('preregistration changed')
 if read(GATE).get('status')!='passed' or read(SERVER).get('status')!='passed' or read(RECON).get('dispatch_authorized_by_reconciliation') is not True:raise RuntimeError('dispatch gate not satisfied')
 if pre['evidence']['preparation']['sha256']!=sha(PREP) or pre['evidence']['integration_gate']['sha256']!=sha(GATE) or pre['evidence']['server_identity']['sha256']!=sha(SERVER) or pre['evidence']['reconciliation']['sha256']!=sha(RECON):raise RuntimeError('preregistered evidence changed')
 rows=prep.get('arms') or []
 if [x.get('name') for x in rows]!=['control','treatment']:raise RuntimeError('arm order changed')
 for row in rows:
  bundle=Path(row['bundle']); plan=read(bundle/'PLAN.json')
  if (sha(bundle/'SHA256SUMS')!=row['manifest_sha256'] or plan.get('run_id')!=row['run_id'] or plan.get('container')!='arc-second-guess-diff-30min-s20-v4' or plan.get('reuse_running_server') is not True or plan.get('keep_server_running_after_run') is not True or plan.get('query_labels_deployed') is not False or plan.get('task_count')!=30 or plan.get('query_count')!=49 or plan.get('concurrency')!=15 or abs(plan.get('external_budget_seconds')-prep['warm_run_budget_seconds_each'])>1e-9 or plan.get('first_candidate_verifier_receipt') is not (row['name']=='treatment')):raise RuntimeError('frozen arm changed: '+row['name'])
  subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=bundle,check=True)
 return prep,pre

def queue(row:dict,predecessor_unit:str)->dict:
 rid=row['run_id']; bundle=Path(row['bundle']); plan=read(bundle/'PLAN.json'); unit=UNITS[row['name']]; remote_run=f'{REMOTE_ROOT}/{rid}'
 state=remote('systemctl','--user','show',predecessor_unit+'.service','-p','ActiveState','--value')
 if state not in {'active','inactive'}:raise RuntimeError(f'bad predecessor state {predecessor_unit}: {state}')
 if state=='inactive':remote('test','-f',str(plan['predecessor'])+'/TERMINAL')
 if subprocess.run([*SSH,shlex.join(['test','-e',remote_run])],timeout=15).returncode==0:raise FileExistsError(remote_run)
 if remote('systemctl','--user','show',unit+'.service','-p','LoadState','--value')!='not-found':raise RuntimeError('unit exists: '+unit)
 remote('mkdir','-p',remote_run+'/bundle')
 subprocess.run(['rsync','-a','-e',f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',str(bundle)+'/',f'{HOST}:{remote_run}/bundle/'],check=True,timeout=300)
 remote('sh','-c',f'cd {shlex.quote(remote_run+"/bundle")} && sha256sum -c --quiet SHA256SUMS')
 dispatch=remote('systemd-run','--user','--unit='+unit,'--property=KillMode=control-group','/lambda/nfs/east-3/arc2026-drm/venv/bin/python','-u',remote_run+'/bundle/scripts/run_opencode_fixed_run_budget.py','--bundle',remote_run+'/bundle','--run')
 if remote('systemctl','--user','show',unit+'.service','-p','RuntimeMaxUSec','--value')!='infinity':raise RuntimeError('queue lifetime is capped')
 observer='arc-observe-'+unit.removeprefix('arc-')
 subprocess.run(['systemd-run','--user','--unit='+observer,'--property=KillMode=control-group',str(ROOT/'.venv/bin/python'),'-u',str(ROOT/'scripts/observe_opencode_prompt_ablation_20260913.py'),'--run-id',rid,'--unit',unit+'.service'],check=True)
 obs_state=subprocess.check_output(['systemctl','--user','show',observer+'.service','-p','ActiveState','--value'],text=True).strip()
 if obs_state not in {'active','activating'}:raise RuntimeError('observer not live')
 return {'name':row['name'],'run_id':rid,'unit':unit+'.service','observer_unit':observer+'.service','predecessor':plan['predecessor'].rsplit('/',1)[-1],'predecessor_state_at_dispatch':state,'dispatch':dispatch,'bundle_manifest_sha256':row['manifest_sha256']}

def main():
 if RECEIPT.exists():raise FileExistsError(RECEIPT)
 prep,pre=validate(); remote('test','-f',f'{REMOTE_ROOT}/{INITIAL_PREDECESSOR}/TERMINAL')
 # Recheck the exact retained endpoint immediately before queueing.
 if remote('curl','-fsS','--max-time','10','http://127.0.0.1:8042/health')!='':pass
 status('uploading_and_queueing',runs=[])
 queued=[]; predecessor_unit='arc-c15-alloc-challenge-s19'
 for row in prep['arms']:
  item=queue(row,predecessor_unit); queued.append(item); predecessor_unit=UNITS[row['name']]
  status('uploading_and_queueing',runs=queued)
 result={'schema':'opencode-c15-first-candidate-receipt-pair-v6-dispatch-v1','status':'matched_pair_queued_control_running_or_starting_treatment_waiting','queued_unix':time.time(),'preparation_path':str(PREP.relative_to(ROOT)),'preparation_sha256':sha(PREP),'preregistration_path':str(PREREG.relative_to(ROOT)),'preregistration_sha256':sha(PREREG),'runs':queued,'warm_run_budget_seconds_each':prep['warm_run_budget_seconds_each'],'deployment_equivalent_budget_seconds_each':prep['deployment_equivalent_budget_seconds_each'],'query_labels_deployed':False,'promotion_authorized':False,'retained_server_after_pair':True}
 write(RECEIPT,result);status(result['status'],runs=queued,receipt=str(RECEIPT.relative_to(ROOT)));print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
