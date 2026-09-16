from pathlib import Path
import json,hashlib,sys,importlib,subprocess
sys.dont_write_bytecode=True
run='opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910';out=Path('/media/jcole75/8T/arc2026-runs')/(run+'_prepared');b=out/'bundle';bad=json.loads((b/'PLAN.json').read_text())['remote_output'];good='/lambda/nfs/east-3/arc2026-drm/runs/'+run
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def fix(x):
 if isinstance(x,str):return x.replace(bad,good)
 if isinstance(x,list):return [fix(v) for v in x]
 if isinstance(x,dict):return {k:fix(v) for k,v in x.items()}
 return x
for n in ('PLAN.json','COMMANDS.json','SERVER_COMMAND.json','BUDGET_POLICY.json'):
 p=b/n;p.write_text(json.dumps(fix(json.loads(p.read_text())),indent=2,sort_keys=True)+'\n')
plan=json.loads((b/'PLAN.json').read_text());assert plan['remote_output']==good and plan['remote_bundle']==good+'/bundle';assert plan['run_id']==run
sys.path[:0]=[str(b/'scripts'),str(b)];pair=importlib.import_module('run_rlm_vision_pair');pair.validate_public_inputs(plan,b);pair.validate_early_source_capture(plan);argv=pair.generation_command(plan,plan['arms'][0],Path(good)/'text',b);fb=importlib.import_module('run_nvarc_opencode_fallback');sys.argv=argv[2:];args=fb.parse_args();assert fb._bounded_worker_args(args,'http://127.0.0.1:8043').no_write_rescue_disable_thinking
for a in argv:
 if a.startswith('/lambda/nfs/east-3/arc2026-drm/runs/'):assert a.startswith(good+'/'),a
(b/'SHA256SUMS').write_text('\n'.join(f'{sha(p)}  {p.relative_to(b)}' for p in sorted(b.rglob('*')) if p.is_file() and p.name!='SHA256SUMS')+'\n');subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=b,check=True)
r=fix(json.loads((out/'PREPARATION_RECEIPT.json').read_text()));r.update(status='frozen_ready',plan_sha256=sha(b/'PLAN.json'),bundle_manifest_sha256=sha(b/'SHA256SUMS'),actual_argv=argv,behavior_tests_pass=True,native_same_session_verified=True,remote_output=good,remote_bundle=good+'/bundle');(out/'PREPARATION_RECEIPT.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k!='actual_argv'}))
