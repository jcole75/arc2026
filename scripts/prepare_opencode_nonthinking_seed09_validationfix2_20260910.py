import json,hashlib,shutil,sys,subprocess,importlib
from pathlib import Path
sys.dont_write_bytecode=True
base=Path('/media/jcole75/8T/arc2026-runs');old='opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_random15_20260910_validationfix2';new='opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_seed09_random15_20260910_validationfix2';src=base/(old+'_prepared')/'bundle';out=base/(new+'_prepared');b=out/'bundle';assert not out.exists();out.mkdir();shutil.copytree(src,b,ignore=shutil.ignore_patterns('__pycache__','*.pyc'));remote='/lambda/nfs/east-3/arc2026-drm/runs/';prior=json.loads((src/'PLAN.json').read_text())['predecessor']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
canon=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def replace(x):
 if isinstance(x,str):
  if x==prior or x==prior+'/TERMINAL':return remote+old+('/TERMINAL' if x.endswith('/TERMINAL') else '')
  return x.replace(old,new).replace('arc-rlm27-nowrite6-nonthinking-resume-halfbudget-fix2-20260910','arc-rlm27-nowrite6-nonthinking-resume-halfbudget-seed09-fix2-20260910')
 if isinstance(x,list):return [replace(i) for i in x]
 if isinstance(x,dict):return {k:(20260909 if k in ('seed','sampling_seed') and v==20260910 else replace(v)) for k,v in x.items()}
 return x
for n in ('PLAN.json','SERVER_COMMAND.json','COMMANDS.json','BUDGET_POLICY.json'):
 p=b/n;p.write_text(json.dumps(replace(json.loads(p.read_text())),sort_keys=True,indent=2)+'\n')
f=b/'scripts/opencode_matched_eval_policy.py';s=f.read_text();assert s.count('_PUBLIC_SEED = 20260910')==1;f.write_text(s.replace('_PUBLIC_SEED = 20260910','_PUBLIC_SEED = 20260909'))
p=b/'PLAN.json';plan=json.loads(p.read_text());plan['seed']=20260909;plan['seed_repeat_of']=old;plan['source_snapshot']['files']['scripts/opencode_matched_eval_policy.py']=sha(f);plan['source_snapshot']['sha256']=canon(plan['source_snapshot']['files']);plan['source_snapshot_sha256']=plan['source_snapshot']['sha256'];p.write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
sys.path[:0]=[str(b/'scripts'),str(b)];pair=importlib.import_module('run_rlm_vision_pair');pair.validate_public_inputs(plan,b);pair.validate_early_source_capture(plan);argv=pair.generation_command(plan,plan['arms'][0],Path(plan['remote_output'])/'text',b);fb=importlib.import_module('run_nvarc_opencode_fallback');sys.argv=argv[2:];args=fb.parse_args();assert fb._bounded_worker_args(args,'http://127.0.0.1:8043').no_write_rescue_disable_thinking
assert sha(b/'challenges.json')==sha(src/'challenges.json');assert sha(b/'scripts/eval_opencode_precommit_reconcile_arc2.py')==sha(src/'scripts/eval_opencode_precommit_reconcile_arc2.py');assert sha(b/'scripts/run_nvarc_opencode_fallback.py')==sha(src/'scripts/run_nvarc_opencode_fallback.py')
(b/'SHA256SUMS').write_text('\n'.join(f'{sha(p)}  {p.relative_to(b)}' for p in sorted(b.rglob('*')) if p.is_file() and p.name!='SHA256SUMS')+'\n');subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=b,check=True)
q={'run_id':new,'status':'prepared_not_dispatched','plan_sha256':sha(b/'PLAN.json'),'bundle_manifest_sha256':sha(b/'SHA256SUMS'),'source_run_id':old,'seed':20260909,'runtime_delta':'public-seed validator constant only; evaluator/fallback unchanged','input_bytes_unchanged':True,'actual_input_parser_worker_validated':True,'actual_argv':argv,'query_labels_read':False};(out/'PREPARATION_RECEIPT.json').write_text(json.dumps(q,indent=2)+'\n');print(json.dumps({k:v for k,v in q.items() if k!='actual_argv'}))
