import json,hashlib,shutil,subprocess,sys,importlib
from pathlib import Path
sys.dont_write_bytecode=True
srcid='opencode_rlm27_first_candidate_outer_airv_max2_halfbudget_random15_20260910';r='opencode_rlm27_first_candidate_outer_airv_max2_halfbudget_seed09_random15_20260910';base=Path('/media/jcole75/8T/arc2026-runs');src=base/(srcid+'_prepared/bundle');out=base/(r+'_prepared');b=out/'bundle';assert not out.exists();shutil.copytree(src,b,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();original=json.loads((src/'PLAN.json').read_text());pre='/lambda/nfs/east-3/arc2026-drm/runs/'+srcid
oldpre=original['predecessor'];oldcontainer=original['container'];newcontainer='arc-rlm27-first-candidate-outer-airv-max2-seed09-20260910'
def fix(x):
 if isinstance(x,str):
  if x==oldpre or x==oldpre+'/TERMINAL':return pre+('/TERMINAL' if x.endswith('/TERMINAL') else '')
  return x.replace(srcid,r).replace(oldcontainer,newcontainer)
 if isinstance(x,list):return [fix(v) for v in x]
 if isinstance(x,dict):return {k:fix(v) for k,v in x.items()}
 return x
for name in ['PLAN.json','COMMANDS.json','SERVER_COMMAND.json','BUDGET_POLICY.json']:
 p=b/name;p.write_text(json.dumps(fix(json.loads(p.read_text())),sort_keys=True,indent=2)+'\n')
p=b/'scripts/opencode_matched_eval_policy.py';s=p.read_text();assert s.count('_PUBLIC_SEED = 20260910')==1;p.write_text(s.replace('_PUBLIC_SEED = 20260910','_PUBLIC_SEED = 20260909'))
p=b/'PLAN.json';plan=json.loads(p.read_text());plan.update(seed=20260909,predecessor=pre,predecessor_assignment='After outer AIRV seed10 terminal, isolated paired seed09 repeat',matched_control_run_id='opencode_rlm27_first_candidate_thinking_repair_halfbudget_seed09_random15_20260910',matched_pair_id='first_candidate_outer_airv_vs_single_seed09_random15_20260910',source_run_id=srcid);plan['sampling_seed_transport']['plan_seed']=20260909
plan['comparison_limits']=[v.replace('seed20260910','seed20260909') for v in plan['comparison_limits']]
plan['source_snapshot']['files']['scripts/opencode_matched_eval_policy.py']=sha(b/'scripts/opencode_matched_eval_policy.py');plan['source_snapshot']['sha256']=hashlib.sha256(json.dumps(plan['source_snapshot']['files'],sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest();plan['source_snapshot_sha256']=plan['source_snapshot']['sha256'];p.write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
for name in ['challenges.json','empty_baseline.json','INPUT_RECEIPT.json','SOURCE_PANEL_MANIFEST.json']:assert (src/name).read_bytes()==(b/name).read_bytes()
for p in b.rglob('*.py'):
 if p.relative_to(b).parts[0] in ('src','scripts'):
  content=p.read_bytes()
  if p.name=='opencode_matched_eval_policy.py':content=content.replace(b'_PUBLIC_SEED = 20260909',b'_PUBLIC_SEED = 20260910')
  assert content==(src/p.relative_to(b)).read_bytes()
sys.path[:0]=[str(b/'scripts'),str(b)];pair=importlib.import_module('run_rlm_vision_pair');pair.validate_public_inputs(plan,b);argv=pair.generation_command(plan,plan['arms'][0],Path(plan['remote_output'])/'text',b);fb=importlib.import_module('run_nvarc_opencode_fallback');sys.argv=argv[2:];args=fb.parse_args();worker=fb._bounded_worker_args(args,'http://127.0.0.1:8043');assert worker.opencode_variant=='xhigh' and worker.output_limit==32768 and args.airv_mode=='outer_airv' and args.outer_airv_max_samples_per_task==2
(b/'SHA256SUMS').write_text('\n'.join(f'{sha(p)}  {p.relative_to(b)}' for p in sorted(b.rglob('*')) if p.is_file() and p.name!='SHA256SUMS')+'\n');subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=b,check=True)
rj={'run_id':r,'status':'frozen_ready','plan_sha256':sha(b/'PLAN.json'),'bundle_manifest_sha256':sha(b/'SHA256SUMS'),'input_bytes_identical':True,'source_equal_to_outer_airv_seed10_except_sampling_seed':True,'actual_argv':argv,'query_labels_deployed':False};(out/'PREPARATION_RECEIPT.json').write_text(json.dumps(rj,indent=2)+'\n');print(json.dumps({k:v for k,v in rj.items() if k!='actual_argv'}))
